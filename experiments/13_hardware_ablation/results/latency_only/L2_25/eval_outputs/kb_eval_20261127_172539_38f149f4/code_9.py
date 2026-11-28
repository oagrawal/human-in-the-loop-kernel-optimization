import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_conv_postprocess_cpp = r"""
#include <torch/extension.h>

torch::Tensor conv_and_postprocess_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_conv_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/ops/conv2d.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void channel_min_and_tanh_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t spatial_size,
    int64_t total_positions) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base = batch_idx * channels * spatial_size + spatial_idx;

    float minimum = input[base];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value = input[base + static_cast<int64_t>(c) * spatial_size];
        if (isnan(value)) {
            minimum = value;
        } else if (!isnan(minimum) && value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor conv_and_postprocess_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(input.device());

    // Match nn.Conv2d's default stride, padding, dilation, and groups.
    auto conv = at::conv2d(input, weight, bias, {1, 1}, {0, 0}, {1, 1}, 1);

    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto output = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);

    channel_min_and_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_conv_postprocess = load_inline(
    name="fused_conv_channel_min_tanh_operator",
    cpp_sources=_conv_postprocess_cpp,
    cuda_sources=_conv_postprocess_cuda,
    functions=["conv_and_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _conv_postprocess.conv_and_postprocess_cuda(
            x, self.conv.weight, self.conv.bias
        )
