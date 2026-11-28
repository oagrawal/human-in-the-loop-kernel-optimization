import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int total,
    int channels)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int spatial_idx = blockIdx.x * 4 + warp;
    const unsigned mask = 0xffffffffu;

    float local_min = INFINITY;
    int has_nan = 0;

    if (spatial_idx < total) {
        const int base = spatial_idx * channels;
        for (int c = lane; c < channels; c += 32) {
            const float v = conv_out[base + c] + bias[c];
            if (isnan(v)) {
                has_nan = 1;
            } else {
                local_min = fminf(local_min, v);
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);
        local_min = fminf(local_min, other_min);
        has_nan |= other_nan;
    }

    if (lane == 0 && spatial_idx < total) {
        const float value = has_nan ? nanf("") : local_min;
        output[spatial_idx] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(
        conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
        "conv_out must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int n = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    const int total = n * height * width;

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    auto output = torch::empty(
        {n, 1, height, width},
        conv_out.options().memory_format(at::MemoryFormat::ChannelsLast));

    if (total > 0) {
        constexpr int threads = 128;
        const int blocks = (total + 3) / 4;
        fused_post_nhwc_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            total,
            channels);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_channels_last_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_post_module.fused_post(conv_out, self.conv.bias)
