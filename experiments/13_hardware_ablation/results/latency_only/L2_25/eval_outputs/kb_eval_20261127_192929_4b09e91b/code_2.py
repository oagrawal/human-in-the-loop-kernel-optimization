import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/MemoryFormat.h>
#include <ATen/ops/conv2d.h>
#include <optional>
#include <vector>

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input);

torch::Tensor conv_and_postprocess(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};

    auto conv_output = at::conv2d(
        input,
        weight,
        std::optional<torch::Tensor>(bias),
        stride,
        padding,
        dilation,
        1);

    conv_output = conv_output.contiguous(at::MemoryFormat::ChannelsLast);
    return channel_min_and_tanh_cuda(conv_output);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/MemoryFormat.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

__global__ void channel_min_and_tanh_channels_last_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t total_positions) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t position =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (position >= total_positions) {
        return;
    }

    float local_min = CUDART_INF_F;
    int local_min_channel = INT_MAX;
    int local_nan = 0;

    // Each warp processes one spatial position; adjacent lanes read adjacent
    // channels in the channels-last convolution output.
    for (int c = lane; c < channels; c += 32) {
        const float value = input[position * channels + c];
        if (isnan(value)) {
            local_nan = 1;
        } else if (value < local_min ||
                   (value == local_min && c < local_min_channel)) {
            local_min = value;
            local_min_channel = c;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_channel =
            __shfl_down_sync(mask, local_min_channel, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);

        if (other_nan) {
            local_nan = 1;
        }
        if (!local_nan && !other_nan &&
            (other_min < local_min ||
             (other_min == local_min && other_channel < local_min_channel))) {
            local_min = other_min;
            local_min_channel = other_channel;
        }
    }

    if (lane == 0) {
        const float minimum = local_nan ? CUDART_NAN_F : local_min;
        output[position] = tanhf(tanhf(minimum));
    }
}

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(
        input.is_contiguous(at::MemoryFormat::ChannelsLast),
        "input must be contiguous in channels-last format");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total_positions = batch * height * width;

    auto output = torch::empty(
        {batch, 1, height, width},
        input.options().memory_format(at::MemoryFormat::Contiguous));

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_positions + warps_per_block - 1) / warps_per_block);

    channel_min_and_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_extension = load_inline(
    name="conv_channel_min_tanh_channels_last",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_and_postprocess"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _extension.conv_and_postprocess(
            x, self.conv.weight, self.conv.bias
        )
