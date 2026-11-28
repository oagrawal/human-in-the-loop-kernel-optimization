import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define GELU_UNROLL 4

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Fused, vectorized GELU kernel with loop unrolling (UNROLL = 4):
//  - each thread issues GELU_UNROLL independent float4 loads before any math,
//    giving more memory-level parallelism per thread
//  - per-chunk bounds checks against n4 keep the loop safe for any grid size
//  - block 0, thread 0 handles the up-to-3 leftover scalar elements [base, n)
__global__ void __launch_bounds__(256, 6) gelu_fused_kernel(
        const float4* __restrict__ in,
        float4* __restrict__ out,
        const float* __restrict__ in_s,
        float* __restrict__ out_s,
        int64_t n4, int64_t base, int64_t n) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t step = stride * GELU_UNROLL;

    for (int64_t i = tid; i < n4; i += step) {
        // Phase 1: issue all loads first
        float4 v[GELU_UNROLL];
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            const int64_t idx = i + (int64_t)u * stride;
            v[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (idx < n4) {
                v[u] = __ldcs(&in[idx]);
            }
        }

        // Phase 2: compute GELU and issue streaming stores
        #pragma unroll
        for (int u = 0; u < GELU_UNROLL; ++u) {
            const int64_t idx = i + (int64_t)u * stride;
            if (idx < n4) {
                float4 r;
                r.x = gelu_tanh_scalar(v[u].x);
                r.y = gelu_tanh_scalar(v[u].y);
                r.z = gelu_tanh_scalar(v[u].z);
                r.w = gelu_tanh_scalar(v[u].w);
                __stcs(&out[idx], r);
            }
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t j = base; j < n; ++j) {
            out_s[j] = gelu_tanh_scalar(in_s[j]);
        }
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

    const int threads = 256;
    int64_t n4 = n / 4;
    int64_t base = n4 * 4;
    // Each block covers threads * UNROLL float4 chunks in its first pass,
    // so the grid is sized accordingly. Block 0 always exists for the tail.
    int64_t blocks = (n4 + (int64_t)threads * GELU_UNROLL - 1) / ((int64_t)threads * GELU_UNROLL);
    if (blocks < 1) blocks = 1;

    gelu_fused_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(in_ptr),
        reinterpret_cast<float4*>(out_ptr),
        in_ptr,
        out_ptr,
        n4, base, n);

    return out;
}
"""

gelu_cpp_src = "torch::Tensor gelu_tanh_cuda(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_unrolled_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by one fused, vectorized CUDA kernel launch.
    Each thread unrolls its grid-stride loop by 4, issuing four independent
    16-byte loads before any computation to increase memory-level parallelism.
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
