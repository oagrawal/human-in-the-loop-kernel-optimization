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
#include <cuda_runtime.h>
#include <cfloat>

__global__ void bias_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    long long stride_n,
    long long stride_c,
    long long stride_h,
    long long stride_w,
    long long total)
{
    // Each warp handles one logical output pixel and reduces over channels.
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long pixel = static_cast<long long>(blockIdx.x) * 4 + warp_in_block;

    if (pixel >= total) {
        return;
    }

    const long long spatial = static_cast<long long>(height) * width;
    const long long batch_idx = pixel / spatial;
    const long long spatial_idx = pixel - batch_idx * spatial;
    const int h = static_cast<int>(spatial_idx / width);
    const int w = static_cast<int>(spatial_idx - static_cast<long long>(h) * width);

    const long long base =
        batch_idx * stride_n + static_cast<long long>(h) * stride_h +
        static_cast<long long>(w) * stride_w;

    float value = FLT_MAX;
    for (int c = lane; c < channels; c += 32) {
        value = fminf(value, conv[base + static_cast<long long>(c) * stride_c] + bias[c]);
    }

    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fminf(value, __shfl_down_sync(mask, value, offset));
    }

    if (lane == 0) {
        out[pixel] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.dim() == 4, "conv must be a 4D tensor");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total = static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    if (total == 0) {
        return out;
    }

    constexpr int threads = 128;  // Four warps, one pixel per warp.
    const int blocks = static_cast<int>((total + 3) / 4);

    bias_min_tanh_nhwc_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        conv.stride(0),
        conv.stride(1),
        conv.stride(2),
        conv.stride(3),
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_channels_last_ext",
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
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        # This is a no-op when x is already channels-last.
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
