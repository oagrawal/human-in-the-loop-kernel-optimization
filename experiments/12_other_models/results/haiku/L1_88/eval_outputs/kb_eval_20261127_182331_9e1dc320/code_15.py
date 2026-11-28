import math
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

// Batched/pipelined main path: each thread issues GELU_UNROLL independent
// 16-byte loads before any compute, so several DRAM requests are in flight per thread.
// Slots of one block cover a contiguous chunk of blockDim.x * GELU_UNROLL float4s.
__global__ void gelu_fused_vec4_pipe_kernel(const float4* __restrict__ in,
                                            float4* __restrict__ out,
                                            int64_t n4) {
    const int64_t step = blockDim.x;
    const int64_t base = (int64_t)blockIdx.x * step * GELU_UNROLL + threadIdx.x;

    float4 v[GELU_UNROLL];
    // Phase 1: issue all loads.
    #pragma unroll
    for (int u = 0; u < GELU_UNROLL; ++u) {
        int64_t i = base + (int64_t)u * step;
        v[u] = (i < n4) ? in[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // Phase 2: compute and store.
    #pragma unroll
    for (int u = 0; u < GELU_UNROLL; ++u) {
        int64_t i = base + (int64_t)u * step;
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

    const int threads = 256;
    int64_t n4 = n / 4;
    if (n4 > 0) {
        int64_t per_block = (int64_t)threads * GELU_UNROLL;
        int64_t blocks = (n4 + per_block - 1) / per_block;
        gelu_fused_vec4_pipe_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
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
    name="gelu_fused_pipe_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    with batched independent 16-byte loads per thread for better memory-level parallelism.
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
