import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gelu_cpp_source = r"""
#include <torch/extension.h>

void gelu_kernel_launcher(torch::Tensor input, torch::Tensor output);

torch::Tensor gelu_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    auto output = torch::empty_like(input);
    gelu_kernel_launcher(input, output);
    return output;
}
"""

gelu_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void gelu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t n
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (; i < n; i += stride) {
        const float x = input[i];
        const float x3 = x * x * x;
        const float u = 0.7978845608028654f * (x + 0.044715f * x3);
        output[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

void gelu_kernel_launcher(torch::Tensor input, torch::Tensor output) {
    const int64_t n = input.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>(
        min<int64_t>((n + threads - 1) / threads, 65535)
    );

    gelu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

gelu_extension = load_inline(
    name="fused_gelu_extension",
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
