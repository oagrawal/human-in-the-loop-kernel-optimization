import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias);

torch::Tensor fused_reduce(torch::Tensor input, torch::Tensor bias) {
    return fused_reduce_cuda(input, bias);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_bias_min_tanh_channels_last_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_pixels,
    int group_size,
    int pixels_per_block) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int pixels_per_warp = 32 / group_size;
    const int lane_group = lane / group_size;
    const int lane_channel = lane % group_size;

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * pixels_per_block +
        warp * pixels_per_warp + lane_group;

    float minimum = CUDART_INF_F;
    int has_nan = 0;

    if (pixel < total_pixels) {
        for (int c = lane_channel; c < channels; c += group_size) {
            const float value = input[pixel * channels + c] + bias[c];
            if (isnan(value)) {
                has_nan = 1;
            } else if (value < minimum) {
                minimum = value;
            }
        }
    }

    // Reduce within this pixel's lane subgroup.
    for (int offset = group_size / 2; offset > 0; offset >>= 1) {
        const float other_min =
            __shfl_down_sync(0xffffffff, minimum, offset, group_size);
        const int other_nan =
            __shfl_down_sync(0xffffffff, has_nan, offset, group_size);
        minimum = fminf(minimum, other_min);
        has_nan |= other_nan;
    }

    if (lane_channel == 0 && pixel < total_pixels) {
        const float reduced = has_nan ? nanf("") : minimum;
        output[pixel] = tanhf(tanhf(reduced));
    }
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");

    const int n = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int64_t total_pixels = static_cast<int64_t>(n) * height * width;

    int group_size = 1;
    while (group_size < channels && group_size < 32) {
        group_size <<= 1;
    }

    constexpr int threads = 128;
    const int pixels_per_warp = 32 / group_size;
    const int pixels_per_block = 4 * pixels_per_warp;
    const int blocks = static_cast<int>(
        (total_pixels + pixels_per_block - 1) / pixels_per_block);

    auto output = torch::empty({n, 1, height, width}, input.options());

    fused_bias_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        total_pixels,
        group_size,
        pixels_per_block
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_channels_last_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _EXT.fused_reduce(y, self.conv.bias)
