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

__global__ void fused_post_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int total,
    int channels,
    int height,
    int width)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int plane = height * width;
    const int n = idx / plane;
    const int p = idx - n * plane;
    const int pixel_base = (n * plane + p) * channels;

    float min_val = INFINITY;
    for (int c = 0; c < channels; ++c) {
        const float v = conv_out[pixel_base + c] + bias[c];
        if (isnan(v)) {
            min_val = v;
        } else if (!isnan(min_val) && v < min_val) {
            min_val = v;
        }
    }

    output[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv_out must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int n = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    const int total = n * height * width;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    c10::cuda::CUDAGuard device_guard(conv_out.device());
    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    if (total > 0) {
        fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            total,
            channels,
            height,
            width);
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
        self.conv.weight.data = self.conv.weight.data.contiguous(
            memory_format=torch.channels_last
        )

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
