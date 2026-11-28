import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_min_tanh_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor input);
"""

_fused_min_tanh_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int channels,
    int64_t spatial_size,
    int64_t total_positions) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    int64_t n = idx / spatial_size;
    int64_t spatial_idx = idx - n * spatial_size;
    int64_t base = n * channels * spatial_size + spatial_idx;

    float min_value = input[base];
    for (int c = 1; c < channels; ++c) {
        float value = input[base + static_cast<int64_t>(c) * spatial_size];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }

    output[idx] = tanhf(tanhf(min_value));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);
    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_min_tanh_module = load_inline(
    name="fused_min_tanh_module",
    cpp_sources=_fused_min_tanh_cpp,
    cuda_sources=_fused_min_tanh_cuda,
    functions=["fused_min_tanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return _fused_min_tanh_module.fused_min_tanh_cuda(x)
