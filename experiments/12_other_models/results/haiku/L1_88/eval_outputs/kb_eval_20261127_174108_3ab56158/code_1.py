import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// GELU (tanh approximation) rewritten via the identity
//   0.5 * x * (1 + tanh(u)) = x / (1 + exp(-2u)),  u = k * (x + 0.044715 x^3)
// Using 2u directly avoids the tanhf library routine.
// The exponent is clamped so exp never overflows to inf; for exp(-2u) > e^80
// the result is x / (huge) ~ 0, which matches the GELU limit as x -> -inf.
__device__ __forceinline__ float gelu_scalar(float x) {
    const float k2 = 2.0f * 0.7978845608028654f;  // 2*sqrt(2/pi)
    float inner = k2 * (x + 0.044715f * x * x * x);
    float e = __expf(fminf(-inner, 80.0f));
    return __fdividef(x, 1.0f + e);
}

// Applies GELU to each component of a float4.
__device__ __forceinline__ float4 gelu4(float4 v) {
    float4 r;
    r.x = gelu_scalar(v.x);
    r.y = gelu_scalar(v.y);
    r.z = gelu_scalar(v.z);
    r.w = gelu_scalar(v.w);
    return r;
}

// Vectorized main body: grid-stride loop unrolled 4x so each thread keeps
// four independent 16-byte loads in flight per iteration.
__global__ void gelu_kernel_vec4(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 int64_t n4) {
    const int64_t tid    = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = tid;

    // Main unrolled body: 4 independent loads in flight per thread.
    for (; i + 3 * stride < n4; i += 4 * stride) {
        float4 v0 = in[i];
        float4 v1 = in[i + stride];
        float4 v2 = in[i + 2 * stride];
        float4 v3 = in[i + 3 * stride];
        out[i]              = gelu4(v0);
        out[i + stride]     = gelu4(v1);
        out[i + 2 * stride] = gelu4(v2);
        out[i + 3 * stride] = gelu4(v3);
    }
    // Remainder: at most 3 vectors per thread.
    for (; i < n4; i += stride) {
        out[i] = gelu4(in[i]);
    }
}

// Scalar tail for elements not covered by float4 chunks.
__global__ void gelu_kernel_tail(const float* __restrict__ in,
                                 float* __restrict__ out,
                                 int64_t start,
                                 int64_t n) {
    int64_t idx = start + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = gelu_scalar(in[i]);
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_forward: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_forward: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_forward: input must be contiguous");

    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int threads = 256;
    int64_t n4 = n / 4;

    if (n4 > 0) {
        int64_t blocks64 = (n4 + threads - 1) / threads;
        int blocks = (int)(blocks64 > 8192 ? 8192 : blocks64);
        gelu_kernel_vec4<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t tail_start = n4 * 4;
    int64_t tail_count = n - tail_start;
    if (tail_count > 0) {
        int64_t blocks64 = (tail_count + threads - 1) / threads;
        int blocks = (int)(blocks64 > 1024 ? 1024 : blocks64);
        gelu_kernel_tail<<<blocks, threads, 0, stream>>>(in_ptr, out_ptr, tail_start, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_expfast",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function (tanh approximation),
    computed as x * sigmoid(2u) using a fast exp/divide in a single custom
    CUDA kernel with a 4x unrolled grid-stride loop.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return gelu_ext.gelu_forward(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim)]


def get_init_inputs():
    return []
