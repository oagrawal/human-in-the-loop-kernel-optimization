import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float c = 0.044715f;
    float x3 = x * x * x;
    float inner = k * (x + c * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float4 gelu4(float4 v) {
    float4 r;
    r.x = gelu_tanh_scalar(v.x);
    r.y = gelu_tanh_scalar(v.y);
    r.z = gelu_tanh_scalar(v.z);
    r.w = gelu_tanh_scalar(v.w);
    return r;
}

// Bounded persistent grid-stride kernel, unrolled by 4 with all loads issued first.
__global__ void gelu_fused_vec4_gs_kernel(const float4* __restrict__ in,
                                          float4* __restrict__ out,
                                          int64_t n4) {
    const int64_t s = (int64_t)gridDim.x * blockDim.x;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    // Main unrolled loop: four independent 16-byte loads in flight per thread.
    for (; i + 3 * s < n4; i += 4 * s) {
        float4 v0 = in[i];
        float4 v1 = in[i + s];
        float4 v2 = in[i + 2 * s];
        float4 v3 = in[i + 3 * s];
        out[i]         = gelu4(v0);
        out[i + s]     = gelu4(v1);
        out[i + 2 * s] = gelu4(v2);
        out[i + 3 * s] = gelu4(v3);
    }

    // Remainder loop over float4 elements.
    for (; i < n4; i += s) {
        out[i] = gelu4(in[i]);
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
        int dev = 0;
        int sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

        int64_t full_blocks = (n4 + threads - 1) / threads;
        int64_t max_blocks = (int64_t)sms * 8;  // 8 blocks/SM x 256 threads = 2048 threads/SM
        int64_t blocks = std::min<int64_t>(full_blocks, max_blocks);
        if (blocks < 1) blocks = 1;

        gelu_fused_vec4_gs_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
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
    name="gelu_fused_ext",
    cpp_sources=gelu_cpp_src,
    cuda_sources=gelu_cuda_src,
    functions=["gelu_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    GELU (tanh approximation) computed by a single fused, vectorized CUDA kernel
    using a bounded persistent grid (SM count x 8 blocks) with a 4-way unrolled
    grid-stride loop for improved memory-level parallelism.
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
