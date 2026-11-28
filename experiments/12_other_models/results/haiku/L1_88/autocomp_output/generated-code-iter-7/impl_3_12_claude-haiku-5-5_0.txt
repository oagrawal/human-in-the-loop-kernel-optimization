import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>

// Launch geometry, fixed at compile time so the host path has no
// per-call tuning logic.
constexpr int kThreads = 256;
constexpr int64_t kMaxBlocksVec = 8192;
constexpr int64_t kMaxBlocksTail = 1024;

__device__ __forceinline__ float gelu_scalar(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float inner = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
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
    const int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();

    const int64_t n4 = n / 4;
    const int64_t tail_start = n4 * 4;

    // Common path (n % 4 == 0): exactly one vectorized launch, then return.
    if (tail_start == n) {
        const int64_t blocks64 = (n4 + kThreads - 1) / kThreads;
        const int blocks = (int)std::min<int64_t>(blocks64, kMaxBlocksVec);
        gelu_kernel_vec4<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    // General path: vectorized body followed by scalar tail.
    if (n4 > 0) {
        const int64_t blocks64 = (n4 + kThreads - 1) / kThreads;
        const int blocks = (int)std::min<int64_t>(blocks64, kMaxBlocksVec);
        gelu_kernel_vec4<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const int64_t tail_count = n - tail_start;
    const int64_t tblocks64 = (tail_count + kThreads - 1) / kThreads;
    const int tblocks = (int)std::min<int64_t>(tblocks64, kMaxBlocksTail);
    gelu_kernel_tail<<<tblocks, kThreads, 0, stream>>>(in_ptr, out_ptr, tail_start, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_unroll4_lean",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) implemented as a single fused,
    4x-unrolled vectorized CUDA kernel. The extension entry point is bound
    once at construction so forward() does only the minimal Python work.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._gelu_fwd = gelu_ext.gelu_forward

    def forward(self, x):
        return self._gelu_fwd(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim).cuda()]


def get_init_inputs():
    return []
