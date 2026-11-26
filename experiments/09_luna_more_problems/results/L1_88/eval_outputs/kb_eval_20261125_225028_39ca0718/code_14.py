import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
torch::Tensor gelu_cuda(torch::Tensor x);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff = 0.044715f;
    const float x3 = x * x * x;
    const float u = kSqrtTwoOverPi * (x + kCubicCoeff * x3);
    return 0.5f * x * (1.0f + tanhf(u));
}

__global__ void gelu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t n
) {
    const int64_t vec_idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t vec_count = (n + 3) / 4;

    if (vec_idx < vec_count) {
        const int64_t base = vec_idx * 4;
        if (base + 3 < n) {
            const float4 v = reinterpret_cast<const float4*>(input)[vec_idx];
            float4 r;
            r.x = gelu_value(v.x);
            r.y = gelu_value(v.y);
            r.z = gelu_value(v.z);
            r.w = gelu_value(v.w);
            reinterpret_cast<float4*>(output)[vec_idx] = r;
        } else {
            for (int i = 0; base + i < n; ++i) {
                output[base + i] = gelu_value(input[base + i]);
            }
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto output = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n > 0) {
        constexpr int threads = 256;
        const int64_t vec_count = (n + 3) / 4;
        const int blocks = static_cast<int>((vec_count + threads - 1) / threads);
        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_gelu_extension = load_inline(
    name="fused_tanh_gelu_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["gelu_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _gelu_extension.gelu_cuda(x)
