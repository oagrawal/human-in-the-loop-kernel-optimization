import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Software-pipelined tanh-approximate GELU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float gelu_value(float x) {
    constexpr float alpha = 0.7978845608028654f;
    constexpr float beta = 0.044715f;
    const float x3 = (x * x) * x;
    const float inner = alpha * (x + beta * x3);
    return (0.5f * x) * (1.0f + __tanhf(inner));
}

__device__ __forceinline__ float4 load_four(
    const float* __restrict__ p, int64_t i, int64_t n
) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i + 3 < n) {
        asm volatile(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(p + i)
            : "memory"
        );
    } else {
        if (i + 0 < n) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v.x) : "l"(p + i + 0));
        if (i + 1 < n) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v.y) : "l"(p + i + 1));
        if (i + 2 < n) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v.z) : "l"(p + i + 2));
        if (i + 3 < n) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v.w) : "l"(p + i + 3));
    }
    return v;
}

__device__ __forceinline__ void store_four(
    float* __restrict__ p, int64_t i, int64_t n, const float4& v
) {
    if (i + 3 < n) {
        asm volatile(
            "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(p + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
            : "memory"
        );
    } else {
        if (i + 0 < n) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p + i + 0), "f"(v.x) : "memory");
        if (i + 1 < n) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p + i + 1), "f"(v.y) : "memory");
        if (i + 2 < n) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p + i + 2), "f"(v.z) : "memory");
        if (i + 3 < n) asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p + i + 3), "f"(v.w) : "memory");
    }
}

__device__ __forceinline__ float4 gelu_four(const float4& v) {
    return make_float4(
        gelu_value(v.x), gelu_value(v.y),
        gelu_value(v.z), gelu_value(v.w)
    );
}

__global__ void gelu_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    constexpr int vectors_per_thread = 2;
    const int64_t first =
        static_cast<int64_t>(blockIdx.x) * blockDim.x * 4 * vectors_per_thread
        + static_cast<int64_t>(threadIdx.x) * 4;
    const int64_t second = first + static_cast<int64_t>(blockDim.x) * 4;

    // Issue both independent loads before computing either GELU result.
    const float4 a = load_four(x, first, n);
    const float4 b = load_four(x, second, n);

    const float4 ra = gelu_four(a);
    const float4 rb = gelu_four(b);

    store_four(y, first, n, ra);
    store_four(y, second, n, rb);
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();

    if (n > 0) {
        constexpr int threads = 256;
        constexpr int elements_per_block = threads * 8;
        const int blocks = static_cast<int>(
            (n + elements_per_block - 1) / elements_per_block
        );
        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return y;
}
"""

_GELU_EXTENSION = None


def _get_gelu_extension():
    global _GELU_EXTENSION
    if _GELU_EXTENSION is None:
        _GELU_EXTENSION = load_inline(
            name="fused_tanh_gelu_pipelined_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _GELU_EXTENSION


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._gelu = _get_gelu_extension()

    def forward(self, x):
        return self._gelu.gelu(x)
