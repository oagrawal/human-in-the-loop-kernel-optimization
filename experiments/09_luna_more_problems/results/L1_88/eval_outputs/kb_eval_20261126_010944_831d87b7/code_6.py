import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);
"""

cuda_source = r"""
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

__device__ __forceinline__ void load4_cg(
    const float* p, float& a, float& b, float& c, float& d
) {
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(a), "=f"(b), "=f"(c), "=f"(d)
        : "l"(p)
    );
}

__device__ __forceinline__ float load1_cg(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store4_cs(
    float* p, float a, float b, float c, float d
) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(p), "f"(a), "f"(b), "f"(c), "f"(d)
        : "memory"
    );
}

__device__ __forceinline__ void store1_cs(float* p, float v) {
    asm volatile(
        "st.global.cs.f32 [%0], %1;"
        :
        : "l"(p), "f"(v)
        : "memory"
    );
}

__global__ void gelu_streaming_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t base =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;

    if (base >= n) {
        return;
    }

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) |
          reinterpret_cast<uintptr_t>(y)) & 0xF) == 0;

    if (aligned && base + 3 < n) {
        float a, b, c, d;
        load4_cg(x + base, a, b, c, d);
        store4_cs(
            y + base,
            gelu_one(a),
            gelu_one(b),
            gelu_one(c),
            gelu_one(d)
        );
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t idx = base + k;
            if (idx < n) {
                const float v = load1_cg(x + idx);
                store1_cs(y + idx, gelu_one(v));
            }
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
    constexpr int elements_per_thread = 4;
    constexpr int64_t elements_per_block = threads * elements_per_thread;
    const int blocks = static_cast<int>(
        (n + elements_per_block - 1) / elements_per_block
    );

    if (n > 0) {
        gelu_streaming_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()
        >>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    }

    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_streaming_cache_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return gelu_extension.gelu_cuda(x)
