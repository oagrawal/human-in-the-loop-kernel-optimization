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
#include <ATen/MemoryFormat.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_bias_tanh_channels_last_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int64_t channels)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    float local_min = CUDART_INF_F;
    int has_nan = 0;

    // Channels are adjacent for each pixel in channels-last layout.
    for (int64_t c = lane; c < channels; c += 32) {
        if (pixel < total) {
            const float value = input[pixel * channels + c] + bias[c];
            if (isnan(value)) {
                has_nan = 1;
            } else {
                local_min = fminf(local_min, value);
            }
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        local_min = fminf(local_min, other);
    }
    const int warp_has_nan = __any_sync(mask, has_nan);

    if (lane == 0 && pixel < total) {
        const float min_value = warp_has_nan ? nanf("") : local_min;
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
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total = n * height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());
    if (total == 0) {
        return output;
    }

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    min_bias_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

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
        conv = conv.contiguous(memory_format=torch.channels_last)
        return _fused_ops.fused_min_tanh(conv, self.conv.bias)
