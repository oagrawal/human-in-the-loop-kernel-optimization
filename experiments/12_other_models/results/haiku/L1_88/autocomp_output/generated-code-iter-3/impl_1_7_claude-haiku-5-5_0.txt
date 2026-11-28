import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

// tanh-approximation GELU, FP32, computed entirely in registers.
__device__ __forceinline__ float gelu_f(float v) {
    const float k = 0.7978845608028654f;   // sqrt(2/pi)
    const float c = 0.044715f;
    float inner = k * (v + c * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

// Apply GELU to the four lanes of a float4.
__device__ __forceinline__ float4 gelu4(float4 v) {
    float4 r;
    r.x = gelu_f(v.x);
    r.y = gelu_f(v.y);
    r.z = gelu_f(v.z);
    r.w = gelu_f(v.w);
    return r;
}

// Each thread handles a pair of float4 chunks (2p, 2p+1) per iteration.
// Both 16-byte loads are issued before any compute so that two independent
// memory requests are in flight per thread.
__global__ void gelu_fwd_kernel(const float4* __restrict__ in,
                                float4* __restrict__ out,
                                int64_t n4) {
    const int64_t npairs = n4 >> 1;
    const int64_t gstride = (int64_t)gridDim.x * blockDim.x;
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    for (; p < npairs; p += gstride) {
        float4 a = in[2 * p];       // both loads in flight
        float4 b = in[2 * p + 1];
        out[2 * p]     = gelu4(a);
        out[2 * p + 1] = gelu4(b);
    }

    // Odd leftover float4 chunk.
    if ((n4 & 1) && blockIdx.x == 0 && threadIdx.x == 0) {
        out[n4 - 1] = gelu4(in[n4 - 1]);
    }
}

// Scalar tail for numel % 4 != 0.
__global__ void gelu_tail_kernel(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int64_t start,
                                 int64_t n) {
    int64_t i = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_f(in[i]);
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_cuda: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_cuda: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_cuda: input must be contiguous");

    auto out = torch::empty_like(x);
    const int64_t n = x.numel();
    const int64_t n4 = n / 4;
    auto stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;

    if (n4 > 0) {
        int64_t npairs = n4 >> 1;
        int64_t blocks = (npairs + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        if (blocks > 4096) blocks = 4096;
        gelu_fwd_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(x.data_ptr<float>()),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            n4);
    }

    const int64_t tail_start = n4 * 4;
    const int64_t tail = n - tail_start;
    if (tail > 0) {
        int64_t blocks = (tail + threads - 1) / threads;
        gelu_tail_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            x.data_ptr<float>(),
            out.data_ptr<float>(),
            tail_start,
            n);
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_cuda(torch::Tensor x);"

_gelu_ext = load_inline(
    name="gelu_ext",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function (tanh approximation),
    fused into a single custom CUDA kernel with paired float4 loads.
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _gelu_ext.gelu_cuda(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return []
