import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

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

// Single fused kernel:
//  - grid-stride loop over float4 chunks, unrolled 4x for memory-level parallelism
//  - scalar tail (the last n - 4*n4 elements, at most 3) handled by the same threads
//    after the vector loop, so the host issues exactly one launch.
__global__ void gelu_kernel_vec4(const float4* __restrict__ in,
                                 float4* __restrict__ out,
                                 const float* __restrict__ in_s,
                                 float* __restrict__ out_s,
                                 int64_t n4,
                                 int64_t n) {
    const int64_t tid    = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = tid;

    // Main unrolled body: 4 independent 16-byte loads in flight per thread.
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

    // Folded scalar tail: elements [4*n4, n), at most 3 of them.
    for (int64_t t = (n4 << 2) + tid; t < n; t += stride) {
        out_s[t] = gelu_scalar(in_s[t]);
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

    const int threads = 256;
    const int64_t n4 = n / 4;

    int64_t blocks64 = (n4 + threads - 1) / threads;
    if (blocks64 < 1) blocks64 = 1;
    const int blocks = (int)(blocks64 > 8192 ? 8192 : blocks64);

    gelu_kernel_vec4<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(in_ptr),
        reinterpret_cast<float4*>(out_ptr),
        in_ptr,
        out_ptr,
        n4,
        n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

gelu_ext = load_inline(
    name="gelu_fused_fp32_unroll4_single_launch",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_forward"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) in a single fused CUDA kernel.
    The extension function is bound once at construction to reduce per-call
    host dispatch overhead, and the kernel always issues exactly one launch.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._fwd = gelu_ext.gelu_forward

    def forward(self, x):
        return self._fwd(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim)]


def get_init_inputs():
    return []
