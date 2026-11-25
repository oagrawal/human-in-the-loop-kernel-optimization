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

__global__ void fused_bias_min_tanh_channels_last(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_pixels) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (pixel >= total_pixels) {
        return;
    }

    float local_min = CUDART_INF_F;
    int has_nan = 0;

    // The convolution output is channels-last, so channels for a pixel
    // occupy consecutive elements.
    for (int c = lane; c < channels; c += 32) {
        const float value = input[pixel * channels + c] + bias[c];
        if (isnan(value)) {
            has_nan = 1;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(0xffffffff, local_min, offset);
        const int other_nan = __shfl_down_sync(0xffffffff, has_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = has_nan ? CUDART_NAN_F : local_min;
        output[pixel] = tanhf(tanhf(minimum));
    }
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "input and bias must be float32");
    TORCH_CHECK(input.dim() == 4 && bias.dim() == 1,
                "expected a 4D input and 1D bias");
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last");

    const int n = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int64_t total_pixels =
        static_cast<int64_t>(n) * height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());

    constexpr int threads = 256;  // Eight warps, one pixel per warp.
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    if (total_pixels > 0) {
        fused_bias_min_tanh_channels_last<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()
        >>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_pixels
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_channels_last_ext",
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
