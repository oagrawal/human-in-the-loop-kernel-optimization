import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_f(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    const float a = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k * (x + a * x * x * x)));
}

// Vectorized path: 4 elements per thread access (16-byte aligned pointers).
__global__ void gelu_fused_kernel(const float4* __restrict__ in,
                                  float4* __restrict__ out,
                                  int64_t n4) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         i < n4;
         i += (int64_t)gridDim.x * blockDim.x) {
        float4 v = in[i];
        float4 r;
        r.x = gelu_f(v.x);
        r.y = gelu_f(v.y);
        r.z = gelu_f(v.z);
        r.w = gelu_f(v.w);
        out[i] = r;
    }
}

// Scalar path: handles the tail (or the whole tensor if misaligned).
__global__ void gelu_scalar_kernel(const float* __restrict__ in,
                                   float* __restrict__ out,
                                   int64_t start,
                                   int64_t n) {
    for (int64_t i = start + blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        out[i] = gelu_f(in[i]);
    }
}

torch::Tensor gelu_fused_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "gelu_fused_cuda: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "gelu_fused_cuda: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "gelu_fused_cuda: input must be contiguous");

    auto out = torch::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const float* in_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    const bool aligned =
        (reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out_ptr) % 16 == 0);

    int64_t n4 = aligned ? (n / 4) : 0;
    const int threads = 256;

    if (n4 > 0) {
        int64_t blocks = (n4 + threads - 1) / threads;
        const int64_t max_blocks = 65535LL * 4;
        if (blocks > max_blocks) blocks = max_blocks;
        gelu_fused_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4);
    }

    const int64_t tail_start = n4 * 4;
    if (tail_start < n) {
        const int64_t tail_len = n - tail_start;
        int64_t blocks = (tail_len + threads - 1) / threads;
        const int64_t max_blocks = 65535LL * 4;
        if (blocks > max_blocks) blocks = max_blocks;
        gelu_scalar_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
            in_ptr, out_ptr, tail_start, n);
    }

    return out;
}
"""

gelu_cpp_source = "torch::Tensor gelu_fused_cuda(torch::Tensor x);"

_gelu_ext = load_inline(
    name="gelu_fused_ext",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_fused_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
)


class ModelNew(nn.Module):
    """
    GELU activation (tanh approximation) fused into a single custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self._gelu_ext = _gelu_ext

    def forward(self, x):
        return self._gelu_ext.gelu_fused_cuda(x)


batch_size = 8192
dim = 8192


def get_inputs():
    return [torch.rand(batch_size, dim, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return []
