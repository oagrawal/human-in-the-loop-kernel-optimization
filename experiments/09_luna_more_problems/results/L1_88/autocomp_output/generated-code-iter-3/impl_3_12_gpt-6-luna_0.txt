import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_forward(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gelu_forward, "Streaming-cache tanh GELU forward");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff = 0.044715f;

    const float x3 = (x * x) * x;
    const float z = kSqrtTwoOverPi * (x + kCubicCoeff * x3);
    return 0.5f * x * (1.0f + __tanhf(z));
}

__global__ void gelu_vec4_streaming_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t n_vec4)
{
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t i =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec4;
         i += stride) {
        const float* src = input + i * 4;
        float* dst = output + i * 4;

        float x0, x1, x2, x3;

        // Bypass L1 for this one-pass input stream.
        asm volatile(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
            : "l"(src));

        const float y0 = gelu_value(x0);
        const float y1 = gelu_value(x1);
        const float y2 = gelu_value(x2);
        const float y3 = gelu_value(x3);

        // Mark output stores as streaming.
        asm volatile(
            "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
            :
            : "l"(dst), "f"(y0), "f"(y1), "f"(y2), "f"(y3)
            : "memory");
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.numel() % 4 == 0,
                "input element count must be divisible by four");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);

    const int64_t n_vec4 = x.numel() / 4;
    if (n_vec4 == 0) {
        return y;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>(8192, (n_vec4 + threads - 1) / threads));

    gelu_vec4_streaming_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n_vec4);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._cuda_module = load_inline(
            name="gelu_vec4_streaming_cache_v1",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=None,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )

    def forward(self, x):
        return self._cuda_module.forward(x)
