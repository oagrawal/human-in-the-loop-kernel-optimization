import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu_forward", &gelu_forward, "Fused GELU forward");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float v) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    const float v3 = v * v * v;
    const float t = kSqrtTwoOverPi * (v + 0.044715f * v3);
    return 0.5f * v * (1.0f + tanhf(t));
}

__global__ void fused_gelu_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t vec_count = n / 4;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);

    for (int64_t i = tid; i < vec_count; i += stride) {
        const float4 a = x4[i];
        y4[i] = make_float4(
            gelu_value(a.x),
            gelu_value(a.y),
            gelu_value(a.z),
            gelu_value(a.w)
        );
    }

    const int64_t tail_start = vec_count * 4;
    const int64_t remainder = n - tail_start;
    for (int64_t r = tid; r < remainder; r += stride) {
        y[tail_start + r] = gelu_value(x[tail_start + r]);
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    constexpr int threads = 256;
    constexpr int max_blocks = 4096;
    const int64_t vec_count = n / 4;
    int blocks = static_cast<int>(
        std::min<int64_t>((vec_count + threads - 1) / threads, max_blocks)
    );
    if (blocks < 1) {
        blocks = 1;
    }

    fused_gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._extension = load_inline(
            name="fused_gelu_inline_cuda",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )

    def forward(self, x):
        return self._extension.gelu_forward(x)
