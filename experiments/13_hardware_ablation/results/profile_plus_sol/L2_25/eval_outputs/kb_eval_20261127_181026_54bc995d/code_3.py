import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_post_channels_last_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    if (pixel >= total) {
        return;
    }

    float local_min = CUDART_INF_F;
    int local_nan = 0;

    for (int64_t c = lane; c < channels; c += 32) {
        const float value = x[pixel * channels + c] + bias[c];
        if (isnan(value)) {
            local_nan = 1;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        local_nan |= other_nan;
    }

    if (lane == 0) {
        out[pixel] = local_nan ? CUDART_NAN_F : tanhf(tanhf(local_min));
    }
}

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(bias.dim() == 1, "bias must be one-dimensional");
    TORCH_CHECK(
        x.is_contiguous(c10::MemoryFormat::ChannelsLast),
        "x must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    TORCH_CHECK(bias.size(0) == channels, "bias size must match channels");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty(
        {n, 1, h, w},
        x.options().memory_format(c10::MemoryFormat::ChannelsLast));

    const int64_t total = n * h * w;
    constexpr int threads = 128;
    const int blocks = static_cast<int>((total + 3) / 4);

    fused_post_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_bias_min_tanh_channels_last_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        conv = self.conv
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        return _get_fused_extension().fused_post(y, conv.bias)
