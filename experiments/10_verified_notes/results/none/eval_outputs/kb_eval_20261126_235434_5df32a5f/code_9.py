import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>

__global__ void bias_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total_pixels)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * warps_per_block + warp_in_block;

    if (pixel >= total_pixels) {
        return;
    }

    float local_min = FLT_MAX;

    // The channels for each pixel are contiguous in channels-last format.
    for (int base = 0; base < channels; base += 32) {
        const int c = base + lane;
        if (c < channels) {
            local_min = fminf(local_min, conv[pixel * channels + c] + bias[c]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_min = fminf(
            local_min,
            __shfl_down_sync(0xffffffff, local_min, offset));
    }

    if (lane == 0) {
        out[pixel] = tanhf(tanhf(local_min));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv must be channels-last");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total_pixels =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    bias_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="channels_last_fused_bias_min_tanh_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
