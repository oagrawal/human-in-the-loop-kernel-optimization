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

__global__ void fused_post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t total
) {
    const int64_t p =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) {
        return;
    }

    const int64_t hw = height * width;
    const int64_t n = p / hw;
    const int64_t spatial = p - n * hw;
    const int64_t base = n * channels * hw + spatial;

    float min_value = x[base] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
        const float value = x[base + c * hw] + bias[c];

        // Propagate NaNs, matching the channel-wise torch.min reduction.
        if (value != value) {
            min_value = value;
        } else if (min_value == min_value && value < min_value) {
            min_value = value;
        }
    }

    const float first_tanh = tanhf(min_value);
    out[p] = tanhf(first_tanh);
}

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t total = n * height * width;

    auto out = torch::empty({n, 1, height, width}, x.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_post_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream().stream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            height,
            width,
            total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="fused_conv_post_ops",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        y = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _get_extension().fused_post(y, self.conv.bias)
