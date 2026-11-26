import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float gelu_one(float v) {
    const float x3 = v * v * v;
    const float t = tanhf(0.7978845608028654f * (v + 0.044715f * x3));
    return (0.5f * v) * (1.0f + t);
}

template <bool Aligned>
__global__ void gelu_eight_per_thread_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t base =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;

    if (base >= n) {
        return;
    }

    if constexpr (Aligned) {
        if (base + 7 < n) {
            const float4 a0 = reinterpret_cast<const float4*>(x)[base / 4];
            const float4 a1 = reinterpret_cast<const float4*>(x)[base / 4 + 1];

            float4 b0, b1;
            b0.x = gelu_one(a0.x);
            b0.y = gelu_one(a0.y);
            b0.z = gelu_one(a0.z);
            b0.w = gelu_one(a0.w);
            b1.x = gelu_one(a1.x);
            b1.y = gelu_one(a1.y);
            b1.z = gelu_one(a1.z);
            b1.w = gelu_one(a1.w);

            reinterpret_cast<float4*>(y)[base / 4] = b0;
            reinterpret_cast<float4*>(y)[base / 4 + 1] = b1;
            return;
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int64_t idx = base + k;
        if (idx < n) {
            y[idx] = gelu_one(x[idx]);
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    constexpr int threads = 256;
    constexpr int64_t elements_per_block = threads * 8;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    if (n > 0) {
        const bool aligned =
            ((reinterpret_cast<uintptr_t>(x.data_ptr<float>()) |
              reinterpret_cast<uintptr_t>(y.data_ptr<float>())) & 0xF) == 0;

        if (aligned) {
            gelu_eight_per_thread_kernel<true>
                <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<float>(), y.data_ptr<float>(), n
                );
        } else {
            gelu_eight_per_thread_kernel<false>
                <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<float>(), y.data_ptr<float>(), n
                );
        }
    }
    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_eight_per_thread_cuda",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_extension.gelu_cuda(x)
