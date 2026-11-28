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
#include <cstdint>

__device__ __forceinline__ bool is_nan_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return ((bits & 0x7f800000u) == 0x7f800000u) &&
           ((bits & 0x007fffffu) != 0);
}

__global__ void channel_min_and_tanh_nhwc_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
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
    int has_nan = 0;

    // Channels are contiguous in the channels-last convolution output.
    for (int c = lane; c < channels; c += 32) {
        const float value = input[position * channels + c];
        if (is_nan_bits(value)) {
            has_nan = 1;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = has_nan ? __int_as_float(0x7fffffff) : local_min;
        output[position] = __tanhf(__tanhf(minimum));
    }
}

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");
    TORCH_CHECK(
        input.is_contiguous(at::MemoryFormat::ChannelsLast),
        "input must be channels-last contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total_positions = batch * height * width;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_positions + warps_per_block - 1) / warps_per_block);

    if (blocks > 0) {
        channel_min_and_tanh_nhwc_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_positions);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_extension = load_inline(
    name="conv_and_channel_min_tanh_channels_last",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_and_postprocess"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).to(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _extension.conv_and_postprocess(
            x, self.conv.weight, self.conv.bias
        )
