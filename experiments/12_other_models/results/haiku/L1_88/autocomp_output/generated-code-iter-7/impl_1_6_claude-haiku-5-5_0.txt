import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// GELU (tanh approximation) via the identity:
//   0.5 * (1 + tanh(u)) = sigmoid(2u) = 1 / (1 + exp(-2u))
// so gelu(x) = x / (1 + exp(-2 * inner)), with inner = k * (x + c * x^3).
__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    // inner = k*(x + c*x^3) = k*x*(1 + c*x*x); gelu = x * sigmoid(2*inner)
    float inner2 = -2.0f * k * x * fmaf(c * x, x, 1.0f);
    return __fdividef(x, 1.0f + __expf(inner2));
}

// Unrolled vectorized path: each thread handles UNROLL float4s per iteration.
// All loads are issued before any math so that UNROLL independent 16-byte
// loads are in flight per thread. Guards handle n4 not divisible by
// blockDim * UNROLL, and the grid-stride loop keeps the kernel correct for
// any size.
template <int UNROLL>
__global__ void __launch_bounds__(256)
gelu_fused_vec4_kernel(const float4* __restrict__ in,
                       float4* __restrict__ out,
                       int64_t n4) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t base = tid; base < n4; base += stride * UNROLL) {
        float4 v[UNROLL];

        // Phase 1: issue all loads.
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int64_t i = base + (int64_t)u * stride;
            if (i < n4) {
                v[u] = in[i];
            }
        }

        // Phase 2: compute and store.
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int64_t i = base + (int64_t)u * stride;
            if (i < n4) {
                float4 r;
                r.x = gelu_tanh_scalar(v[u].x);
                r.y = gelu_tanh_scalar(v[u].y);
                r.z = gelu_tanh_scalar(v[u].z);
                r.w = gelu_tanh_scalar(v[u].w);
                out[i] = r;
            }
        }
    }
}

// Tail path: up to 3 leftover elements starting at `base`.
__global__ void gelu_fused_tail_kernel(const float* __restrict__ in,
                                       float* __restrict__ out,
                                       int64_t base,
                                       int64_t n) {
    int64_t i = base + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_tanh_scalar(in[i]);
    }
}

torch::Tensor gelu_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_tanh_cuda: input must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_tanh_cuda: input must be float32");

    auto xc = x.contiguous();
    auto out = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = xc.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int threads = 256;
    constexpr int UNROLL = 4;
    int64_t n4 = n / 4;
    if (n4 > 0) {
        int64_t blocks = (n4 + (int64_t)threads * UNROLL - 1) / ((int64_t)threads * UNROLL);
        gelu_fused_vec4_kernel<UNROLL><<<(unsigned int)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
    }

    int64_t rem_base = n4 * 4;
    int64_t rem = n - rem_base;
    if (rem > 0) {
        gelu_fused_tail_kernel<<<1, threads, 0, stream>>>(in_ptr, out_ptr, rem_base, n);
    }

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_unroll_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    with explicit 4-way unrolling per thread: all loads are issued first, then
    the GELU math and stores are performed. Uses the sigmoid identity
    gelu(x) = x / (1 + exp(-2*inner)).
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_tanh_cuda(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda")]


def get_init_inputs():
    return []
