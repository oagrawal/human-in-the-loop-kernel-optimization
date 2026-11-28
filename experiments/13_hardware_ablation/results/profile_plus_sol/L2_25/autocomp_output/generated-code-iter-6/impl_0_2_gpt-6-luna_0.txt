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

__global__ void fused_post_channels_last_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int channels)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;

    if (pixel >= total) {
        return;
    }

    float local_min = INFINITY;
    int has_nan = 0;

    // Each warp processes one pixel; adjacent lanes read adjacent channels.
    for (int c = lane; c < channels; c += 32) {
        const float v = conv_out[pixel * channels + c] + bias[c];
        if (isnan(v)) {
            has_nan = 1;
        } else {
            local_min = fminf(local_min, v);
        }
    }

    constexpr unsigned FULL_MASK = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(FULL_MASK, local_min, offset);
        const int other_nan = __shfl_down_sync(FULL_MASK, has_nan, offset);
        local_min = fminf(local_min, other_min);
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float min_val = has_nan ? nanf("") : local_min;
        output[pixel] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be four-dimensional");
    TORCH_CHECK(
        conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
        "conv_out must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t n = conv_out.size(0);
    const int channels = static_cast<int>(conv_out.size(1));
    const int64_t height = conv_out.size(2);
    const int64_t width = conv_out.size(3);
    const int64_t total = n * height * width;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    c10::cuda::CUDAGuard device_guard(conv_out.device());
    constexpr int threads = 128;
    constexpr int warps_per_block = 4;
    const int blocks = static_cast<int>((total + warps_per_block - 1) / warps_per_block);

    fused_post_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
