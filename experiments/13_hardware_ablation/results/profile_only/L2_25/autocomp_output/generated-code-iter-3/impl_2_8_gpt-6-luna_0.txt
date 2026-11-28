import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void min_bias_tanh_channels_last_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int64_t channels)
{
    constexpr unsigned full_mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
    if (pixel >= total_pixels) {
        return;
    }

    float local_min = CUDART_INF_F;
    int saw_nan = 0;

    // Each warp reduces the contiguous channel values for one pixel.
    for (int64_t c = lane; c < channels; c += 32) {
        const float value = input[pixel * channels + c] + bias[c];
        if (isnan(value)) {
            saw_nan = 1;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(full_mask, local_min, offset);
        const int other_nan = __shfl_down_sync(full_mask, saw_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        saw_nan |= other_nan;
    }

    if (lane == 0) {
        const float min_value = saw_nan ? CUDART_NAN_F : local_min;
        output[pixel] = tanhf(tanhf(min_value));
    }
}

torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias)
{
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "bias must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int64_t total_pixels = n * height * width;
    auto output = torch::empty({n, 1, height, width}, input.options());

    if (total_pixels == 0) {
        return output;
    }

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    min_bias_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            total_pixels,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_ops = load_inline(
    name="fused_channel_min_tanh_channels_last",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_min_tanh"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_ops.fused_min_tanh(conv, self.conv.bias)
