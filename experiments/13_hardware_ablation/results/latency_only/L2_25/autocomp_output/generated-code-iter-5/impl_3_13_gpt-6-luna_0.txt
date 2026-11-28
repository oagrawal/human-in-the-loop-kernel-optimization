import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_channels_last",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output);

torch::Tensor fused_post(torch::Tensor input) {
    const auto n = input.size(0);
    const auto h = input.size(2);
    const auto w = input.size(3);

    auto output = torch::empty({n, 1, h, w}, input.options());
    launch_fused_min_tanh(input, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t total,
    int64_t channels,
    int64_t plane_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t batch = idx / plane_size;
    const int64_t pixel = idx - batch * plane_size;

    // Input is logically NCHW and physically channels-last.
    const int64_t base = batch * channels * plane_size + pixel * channels;

    float minimum = input[base];
    bool nan_seen = isnan(minimum);

    for (int64_t c = 1; c < channels; ++c) {
        const float value = input[base + c];
        if (isnan(value)) {
            minimum = value;
            nan_seen = true;
        } else if (!nan_seen && value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t plane_size = input.size(2) * input.size(3);
    const int64_t total = n * plane_size;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        channels,
        plane_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_post"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _fused_post.fused_post(self.conv(x))
