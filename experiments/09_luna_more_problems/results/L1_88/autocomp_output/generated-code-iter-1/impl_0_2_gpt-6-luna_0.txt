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

__global__ void gelu_kernel(const float* x, float* y, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = x[idx];
        const float x3 = v * v * v;
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * x3));
        y[idx] = (0.5f * v) * (1.0f + t);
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
    const int blocks = static_cast<int>((n + threads - 1) / threads);

    if (n > 0) {
        gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n);
    }
    return y;
}
"""

gelu_extension = load_inline(
    name="fused_gelu_cuda",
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
