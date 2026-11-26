import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Eight-elements-per-thread tanh-approximate GELU");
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

__device__ __forceinline__ float load_cg(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void store_cs(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__global__ void gelu_kernel_8(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    const int64_t i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;

    if (i + 7 < n) {
        float4 a, b;
        asm volatile(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w)
            : "l"(x + i));
        asm volatile(
            "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w)
            : "l"(x + i + 4));

        const float4 ra = make_float4(
            gelu_value(a.x), gelu_value(a.y),
            gelu_value(a.z), gelu_value(a.w));
        const float4 rb = make_float4(
            gelu_value(b.x), gelu_value(b.y),
            gelu_value(b.z), gelu_value(b.w));

        asm volatile(
            "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(y + i), "f"(ra.x), "f"(ra.y), "f"(ra.z), "f"(ra.w)
            : "memory");
        asm volatile(
            "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(y + i + 4), "f"(rb.x), "f"(rb.y), "f"(rb.z), "f"(rb.w)
            : "memory");
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (i + k < n) {
                store_cs(y + i + k, gelu_value(load_cg(x + i + k)));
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

    if (n > 0) {
        constexpr int threads = 256;
        constexpr int elements_per_thread = 8;
        const int blocks = static_cast<int>(
            (n + threads * elements_per_thread - 1) /
            (threads * elements_per_thread));

        gelu_kernel_8<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n);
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
            name="fused_tanh_gelu_eight_per_thread_ext",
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
