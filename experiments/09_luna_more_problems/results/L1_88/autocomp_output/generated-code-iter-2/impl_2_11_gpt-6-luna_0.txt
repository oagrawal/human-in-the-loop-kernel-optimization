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

#include <algorithm>
#include <cstdint>

__device__ __forceinline__ float gelu_value(float v) {
    const float x3 = v * v * v;
    const float t = tanhf(0.7978845608028654f * (v + 0.044715f * x3));
    return (0.5f * v) * (1.0f + t);
}

__global__ void gelu_vec_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t n,
    int64_t prefix) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride =
        static_cast<int64_t>(gridDim.x) * blockDim.x;

    const int64_t vector_count = (n - prefix) / 4;

    // Handle the short unaligned prefix and tail.
    if (tid == 0) {
        for (int64_t i = 0; i < prefix; ++i) {
            y[i] = gelu_value(x[i]);
        }

        const int64_t tail_start = prefix + vector_count * 4;
        for (int64_t i = tail_start; i < n; ++i) {
            y[i] = gelu_value(x[i]);
        }
    }

    const float4* x4 = reinterpret_cast<const float4*>(x + prefix);
    float4* y4 = reinterpret_cast<float4*>(y + prefix);

    for (int64_t j = tid; j < vector_count; j += stride) {
        const float4 v = x4[j];
        float4 out;
        out.x = gelu_value(v.x);
        out.y = gelu_value(v.y);
        out.z = gelu_value(v.z);
        out.w = gelu_value(v.w);
        y4[j] = out;
    }
}

torch::Tensor gelu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.numel();
    const uintptr_t input_addr =
        reinterpret_cast<uintptr_t>(x.data_ptr<float>());
    const int64_t residue =
        static_cast<int64_t>((input_addr & 15u) / sizeof(float));
    const int64_t prefix =
        std::min<int64_t>((4 - residue) & 3, n);

    // Give the output the same alignment residue as the input, so both
    // pointers are aligned after advancing by prefix elements.
    auto backing = torch::empty({n + 3}, x.options());
    auto y = backing.narrow(0, residue, n);

    if (n > 0) {
        const int64_t vector_count = (n - prefix) / 4;
        constexpr int threads = 256;
        const int64_t blocks64 = (vector_count + threads - 1) / threads;
        const int blocks = static_cast<int>(blocks64 > 0 ? blocks64 : 1);

        gelu_vec_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n, prefix);
    }

    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_vec_cuda",
    cpp_sources=gelu_cpp_source,
    cuda_sources=gelu_cuda_source,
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
