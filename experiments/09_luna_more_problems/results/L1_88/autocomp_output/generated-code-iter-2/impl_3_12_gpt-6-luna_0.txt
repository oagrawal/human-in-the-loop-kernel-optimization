import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SRC = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor input);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float x) {
    const float inner =
        0.7978845608028654f * (x + 0.044715f * (x * x * x));
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void gelu4_kernel(
    const float4* __restrict__ input,
    float4* __restrict__ output,
    int64_t n4
) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < n4) {
        const float4 v = input[i];
        float4 r;
        r.x = gelu_value(v.x);
        r.y = gelu_value(v.y);
        r.z = gelu_value(v.z);
        r.w = gelu_value(v.w);
        output[i] = r;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const int64_t n = input.numel();
    TORCH_CHECK(n % 4 == 0, "input element count must be divisible by 4");

    auto output = torch::empty_like(input);
    if (n == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int64_t n4 = n / 4;
    const int blocks = static_cast<int>((n4 + threads - 1) / threads);

    gelu4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(input.data_ptr<float>()),
        reinterpret_cast<float4*>(output.data_ptr<float>()),
        n4
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._gelu_module = load_inline(
            name="fused_gelu_inline_cuda",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["gelu_cuda"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )

    def forward(self, x):
        return self._gelu_module.gelu_cuda(x)
