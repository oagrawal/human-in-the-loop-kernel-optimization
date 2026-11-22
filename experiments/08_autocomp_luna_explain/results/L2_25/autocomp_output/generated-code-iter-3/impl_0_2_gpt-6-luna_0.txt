import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int spatial_size)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;

    if (p >= spatial_size) {
        return;
    }

    // The input is logically [N, C, H, W] and physically stored as [N, H, W, C].
    const int pixel_base = (n * spatial_size + p) * channels;
    float minimum = x[pixel_base] + bias[0];

    for (int c = 1; c < channels; ++c) {
        const float value = x[pixel_base + c] + bias[c];
        if (isnan(value)) {
            minimum = value;
        } else if (value < minimum) {
            minimum = value;
        }
    }

    float result = tanhf(minimum);
    result = tanhf(result);
    out[n * spatial_size + p] = result;
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "convolution output must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(x.dim() == 4, "convolution output must be 4D");
    TORCH_CHECK(bias.numel() == x.size(1), "bias size must match channels");
    TORCH_CHECK(x.device() == bias.device(), "inputs must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int spatial_size = height * width;

    auto out = torch::empty(
        {n, 1, height, width},
        x.options().memory_format(at::MemoryFormat::ChannelsLast));

    constexpr int threads = 256;
    const dim3 blocks((spatial_size + threads - 1) / threads, n);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_min_tanh_channels_last_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial_size);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="fused_min_tanh_channels_last",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_ops.fused_min_tanh(conv_out, self.conv.bias)
