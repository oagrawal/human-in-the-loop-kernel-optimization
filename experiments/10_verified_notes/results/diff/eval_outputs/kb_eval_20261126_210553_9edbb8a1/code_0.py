import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t total_positions
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t position =
        static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    if (position >= total_positions) return;

    const int64_t row_offset =
        position * static_cast<int64_t>(channels);

    float min_val = INFINITY;
    int has_nan = 0;

    // Use float4 only when both the convolution row and bias start aligned.
    // Rows aligned to 8 bytes but not 16 bytes retain the float2 path.
    if ((row_offset & 3) == 0) {
        const int vector_count = channels / 4;

        for (int vector_index = lane;
             vector_index < vector_count;
             vector_index += 32) {
            const int channel = vector_index * 4;
            const float4 conv_values =
                reinterpret_cast<const float4*>(
                    conv + row_offset + channel)[0];
            const float4 bias_values =
                reinterpret_cast<const float4*>(bias + channel)[0];

            const float value0 = conv_values.x + bias_values.x;
            const float value1 = conv_values.y + bias_values.y;
            const float value2 = conv_values.z + bias_values.z;
            const float value3 = conv_values.w + bias_values.w;

            if (isnan(value0)) has_nan = 1;
            else min_val = fminf(min_val, value0);
            if (isnan(value1)) has_nan = 1;
            else min_val = fminf(min_val, value1);
            if (isnan(value2)) has_nan = 1;
            else min_val = fminf(min_val, value2);
            if (isnan(value3)) has_nan = 1;
            else min_val = fminf(min_val, value3);
        }

        // At most three channels remain; handle them on lane zero.
        if (lane == 0) {
            const int tail_start = vector_count * 4;
            const int tail_count = channels - tail_start;

            if (tail_count >= 2) {
                const float2 conv_pair =
                    reinterpret_cast<const float2*>(
                        conv + row_offset + tail_start)[0];
                const float2 bias_pair =
                    reinterpret_cast<const float2*>(bias + tail_start)[0];

                const float value0 = conv_pair.x + bias_pair.x;
                const float value1 = conv_pair.y + bias_pair.y;

                if (isnan(value0)) has_nan = 1;
                else min_val = fminf(min_val, value0);
                if (isnan(value1)) has_nan = 1;
                else min_val = fminf(min_val, value1);
            }

            if (tail_count & 1) {
                const int channel = channels - 1;
                const float value =
                    conv[row_offset + channel] + bias[channel];
                if (isnan(value)) has_nan = 1;
                else min_val = fminf(min_val, value);
            }
        }
    } else if ((row_offset & 1) == 0) {
        const int pair_count = channels / 2;

        for (int pair = lane; pair < pair_count; pair += 32) {
            const int channel = pair * 2;
            const float2 conv_pair =
                reinterpret_cast<const float2*>(
                    conv + row_offset + channel)[0];
            const float2 bias_pair =
                reinterpret_cast<const float2*>(bias + channel)[0];

            const float value0 = conv_pair.x + bias_pair.x;
            const float value1 = conv_pair.y + bias_pair.y;

            if (isnan(value0)) has_nan = 1;
            else min_val = fminf(min_val, value0);
            if (isnan(value1)) has_nan = 1;
            else min_val = fminf(min_val, value1);
        }

        if ((channels & 1) && lane == (pair_count & 31)) {
            const int channel = channels - 1;
            const float value =
                conv[row_offset + channel] + bias[channel];
            if (isnan(value)) has_nan = 1;
            else min_val = fminf(min_val, value);
        }
    } else {
        // The row and bias channel addresses cannot be aligned together.
        for (int channel = lane; channel < channels; channel += 32) {
            const float value =
                conv[row_offset + channel] + bias[channel];
            if (isnan(value)) has_nan = 1;
            else min_val = fminf(min_val, value);
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, min_val, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);
        min_val = fminf(min_val, other_min);
        has_nan |= other_nan;
    }

    if (lane == 0) {
        if (has_nan) {
            min_val = nanf("");
        }
        out[position] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int64_t total_positions =
        static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    c10::cuda::CUDAGuard device_guard(conv.device());
    constexpr int threads = 128;
    const int blocks = static_cast<int>((total_positions + 3) / 4);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total_positions
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_post = load_inline(
    name="fused_conv_min_two_tanh_channels_last_float4",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_post.fused_min_tanh_cuda(conv, self.conv.bias)
