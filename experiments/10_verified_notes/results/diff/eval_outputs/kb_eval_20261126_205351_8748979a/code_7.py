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
#include <cstdint>
#include <cmath>

__device__ __forceinline__ void update_min_value(
    float value,
    float& min_val,
    int& has_nan
) {
    if (isnan(value)) {
        has_nan = 1;
    } else {
        min_val = fminf(min_val, value);
    }
}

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

    const float* row = conv + position * channels;
    float min_val = INFINITY;
    int has_nan = 0;

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    if (aligned) {
        const int vector_groups = channels / 4;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* bias4 = reinterpret_cast<const float4*>(bias);

        for (int group = lane; group < vector_groups; group += 32) {
            const float4 cv = row4[group];
            const float4 bv = bias4[group];

            update_min_value(cv.x + bv.x, min_val, has_nan);
            update_min_value(cv.y + bv.y, min_val, has_nan);
            update_min_value(cv.z + bv.z, min_val, has_nan);
            update_min_value(cv.w + bv.w, min_val, has_nan);
        }

        // Handle any channels not covered by complete float4 groups.
        for (int c = vector_groups * 4 + lane; c < channels; c += 32) {
            update_min_value(row[c] + bias[c], min_val, has_nan);
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            update_min_value(row[c] + bias[c], min_val, has_nan);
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
    name="fused_conv_min_two_tanh_channels_last_vectorized",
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
