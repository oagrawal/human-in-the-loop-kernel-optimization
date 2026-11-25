import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias);

torch::Tensor fused_reduce(torch::Tensor input, torch::Tensor bias) {
    return fused_reduce_cuda(input, bias);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits.h>

__global__ void fused_bias_min_tanh_nhwc_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_pixels) {
    constexpr int warp_size = 32;
    const int lane = threadIdx.x & (warp_size - 1);
    const int warp_in_block = threadIdx.x / warp_size;
    const int warps_per_block = blockDim.x / warp_size;

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
    if (pixel >= total_pixels) {
        return;
    }

    // The convolution result is channels-last, so all channel values for a
    // pixel are adjacent in memory.
    float best = CUDART_INF_F;
    int best_channel = INT_MAX;
    int has_nan = 0;

    for (int c = lane; c < channels; c += warp_size) {
        const float value = input[pixel * channels + c] + bias[c];
        if (isnan(value)) {
            has_nan = 1;
        } else if (value < best || (value == best && c < best_channel)) {
            best = value;
            best_channel = c;
        }
    }

    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, best, offset);
        const int other_channel = __shfl_down_sync(mask, best_channel, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);

        if (other < best ||
            (other == best && other_channel < best_channel)) {
            best = other;
            best_channel = other_channel;
        }
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = has_nan ? CUDART_NAN_F : best;
        output[pixel] = tanhf(tanhf(minimum));
    }
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(input.dim() == 4, "input must be a 4D tensor");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int channels = static_cast<int>(input.size(1));
    TORCH_CHECK(bias.numel() == channels,
                "bias length must match the channel dimension");

    const int64_t n = input.size(0);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total_pixels = n * height * width;

    // For a single output channel, contiguous N,H,W storage also has the
    // required physical ordering.
    auto output = torch::empty({n, 1, height, width}, input.options());

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    fused_bias_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        total_pixels
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_nhwc_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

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
        return _EXT.fused_reduce(y, self.conv.bias)
