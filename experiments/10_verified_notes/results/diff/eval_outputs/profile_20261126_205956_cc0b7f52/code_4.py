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

    float min_val = INFINITY;
    int has_nan = 0;

    const float* row = conv + position * channels;

    // A row is suitably aligned for float4 loads when its channel count
    // keeps each row start 16-byte aligned.
    if (((position * channels) & 3) == 0) {
        const int vector_channels = channels & ~3;

        // Each lane processes groups of four adjacent channels.
        for (int c = lane * 4; c < vector_channels; c += 128) {
            const float4 values =
                *reinterpret_cast<const float4*>(row + c);
            const float4 biases =
                *reinterpret_cast<const float4*>(bias + c);

            const float v0 = values.x + biases.x;
            const float v1 = values.y + biases.y;
            const float v2 = values.z + biases.z;
            const float v3 = values.w + biases.w;

            if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) {
                has_nan = 1;
            }
            min_val = fminf(min_val, v0);
            min_val = fminf(min_val, v1);
            min_val = fminf(min_val, v2);
            min_val = fminf(min_val, v3);
        }

        // Handle up to three channels that do not form a complete float4.
        for (int c = vector_channels + lane; c < channels; c += 32) {
            const float value = row[c] + bias[c];
            if (isnan(value)) {
                has_nan = 1;
            } else {
                min_val = fminf(min_val, value);
            }
        }
    } else {
        // Rows that are not 16-byte aligned use scalar loads.
        for (int c = lane; c < channels; c += 32) {
            const float value = row[c] + bias[c];
            if (isnan(value)) {
                has_nan = 1;
            } else {
                min_val = fminf(min_val, value);
            }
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
