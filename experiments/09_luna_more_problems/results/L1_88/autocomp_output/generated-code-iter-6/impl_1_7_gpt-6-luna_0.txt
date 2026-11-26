import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor gelu_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu", &gelu_cuda, "Fused tanh-approximate GELU");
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

__device__ __forceinline__ float4 gelu_float4(float4 v) {
    float4 r;
    r.x = gelu_value(v.x);
    r.y = gelu_value(v.y);
    r.z = gelu_value(v.z);
    r.w = gelu_value(v.w);
    return r;
}

__global__ void gelu_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n
) {
    // Each thread handles two contiguous float4 chunks.
    const int64_t block_start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x * 8;
    const int64_t i0 =
        block_start + static_cast<int64_t>(threadIdx.x) * 4;
    const int64_t i1 = i0 + static_cast<int64_t>(blockDim.x) * 4;

    if (block_start + static_cast<int64_t>(blockDim.x) * 8 <= n) {
        const float4 a = *reinterpret_cast<const float4*>(x + i0);
        const float4 b = *reinterpret_cast<const float4*>(x + i1);
        const float4 ra = gelu_float4(a);
        const float4 rb = gelu_float4(b);
        *reinterpret_cast<float4*>(y + i0) = ra;
        *reinterpret_cast<float4*>(y + i1) = rb;
    } else {
        if (i0 + 3 < n) {
            const float4 a = *reinterpret_cast<const float4*>(x + i0);
            *reinterpret_cast<float4*>(y + i0) = gelu_float4(a);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (i0 + k < n) {
                    y[i0 + k] = gelu_value(x[i0 + k]);
                }
            }
        }

        if (i1 + 3 < n) {
            const float4 b = *reinterpret_cast<const float4*>(x + i1);
            *reinterpret_cast<float4*>(y + i1) = gelu_float4(b);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (i1 + k < n) {
                    y[i1 + k] = gelu_value(x[i1 + k]);
                }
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
        constexpr int threads = 512;
        constexpr int64_t elements_per_block =
            static_cast<int64_t>(threads) * 8;
        const int blocks = static_cast<int>(
            (n + elements_per_block - 1) / elements_per_block
        );

        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            n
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
            name="fused_tanh_gelu_unrolled_ext",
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
