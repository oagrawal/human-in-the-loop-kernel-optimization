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
#include <math_constants.h>

// The convolution result is NCHW contiguous. Threads in a warp process
// adjacent spatial positions, so each channel-plane load is coalesced.
__global__ void fused_bias_min_tanh_nchw_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t height_width,
    int64_t total_pixels) {

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= total_pixels) {
        return;
    }

    const int64_t batch = pixel / height_width;
    const int64_t spatial = pixel - batch * height_width;
    const int64_t input_base = batch * channels * height_width + spatial;

    float minimum = CUDART_INF_F;
    bool has_nan = false;

    for (int c = 0; c < channels; ++c) {
        const float value = input[input_base + static_cast<int64_t>(c) * height_width]
                          + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else {
            minimum = fminf(minimum, value);
        }
    }

    const float value = has_nan ? CUDART_NAN_F : minimum;
    output[pixel] = tanhf(tanhf(value));
}

// Also handle a channels-last convolution result directly if cuDNN returns one.
__global__ void fused_bias_min_tanh_channels_last_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_pixels) {

    constexpr int warps_per_block = 8;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (pixel >= total_pixels) {
        return;
    }

    float minimum = CUDART_INF_F;
    int has_nan = 0;

    for (int c = lane; c < channels; c += 32) {
        const float value = input[pixel * channels + c] + bias[c];
        if (isnan(value)) {
            has_nan = 1;
        } else {
            minimum = fminf(minimum, value);
        }
    }

    const unsigned int nan_lanes = __ballot_sync(0xffffffff, has_nan != 0);

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, minimum, offset);
        minimum = fminf(minimum, other);
    }

    if (lane == 0) {
        const float value = nan_lanes ? CUDART_NAN_F : minimum;
        output[pixel] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_reduce_cuda(torch::Tensor input, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(),
                "input and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat,
                "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");
    TORCH_CHECK(input.dim() == 4,
                "input must be 4D");

    const int64_t n = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t height_width = height * width;
    const int64_t total_pixels = n * height_width;

    auto output = torch::empty({n, 1, height, width}, input.options());
    if (total_pixels == 0) {
        return output;
    }

    if (input.is_contiguous()) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            (total_pixels + threads - 1) / threads);

        fused_bias_min_tanh_nchw_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()
        >>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            height_width,
            total_pixels
        );
    } else {
        TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                    "input must be contiguous in NCHW or channels-last format");

        constexpr int threads = 256;
        constexpr int warps_per_block = threads / 32;
        const int blocks = static_cast<int>(
            (total_pixels + warps_per_block - 1) / warps_per_block);

        fused_bias_min_tanh_channels_last_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()
        >>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_pixels
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_native_layout_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_reduce"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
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
