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

    float min0 = CUDART_INF_F;
    float min1 = CUDART_INF_F;
    float min2 = CUDART_INF_F;
    float min3 = CUDART_INF_F;
    int has_nan0 = 0;
    int has_nan1 = 0;
    int has_nan2 = 0;
    int has_nan3 = 0;

    const int64_t pixel_base = pixel * channels;

    // Process four 32-channel chunks per iteration.
    int base = 0;
    for (; base + 127 < channels; base += 128) {
        const int c0 = base + lane;
        const int c1 = c0 + 32;
        const int c2 = c1 + 32;
        const int c3 = c2 + 32;

        const float v0 = input[pixel_base + c0] + bias[c0];
        const float v1 = input[pixel_base + c1] + bias[c1];
        const float v2 = input[pixel_base + c2] + bias[c2];
        const float v3 = input[pixel_base + c3] + bias[c3];

        if (isnan(v0)) has_nan0 = 1;
        else min0 = fminf(min0, v0);

        if (isnan(v1)) has_nan1 = 1;
        else min1 = fminf(min1, v1);

        if (isnan(v2)) has_nan2 = 1;
        else min2 = fminf(min2, v2);

        if (isnan(v3)) has_nan3 = 1;
        else min3 = fminf(min3, v3);
    }

    // Handle channels not covered by a complete four-chunk iteration.
    for (int c = base + lane; c < channels; c += 32) {
        const float value = input[pixel_base + c] + bias[c];
        if (isnan(value)) has_nan0 = 1;
        else min0 = fminf(min0, value);
    }

    const float thread_min = fminf(fminf(min0, min1), fminf(min2, min3));
    const int thread_has_nan = has_nan0 | has_nan1 | has_nan2 | has_nan3;
    const unsigned int nan_lanes =
        __ballot_sync(0xffffffff, thread_has_nan != 0);

    float minimum = thread_min;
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
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(),
                "bias must be contiguous");

    const int64_t n = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total_pixels = n * height * width;

    auto output = torch::empty({n, 1, height, width}, input.options());
    if (total_pixels == 0) {
        return output;
    }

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
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_EXT = load_inline(
    name="fused_bias_min_tanh_channels_last_ext_unrolled_v2",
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
        y = y.contiguous(memory_format=torch.channels_last)
        return _EXT.fused_reduce(y, self.conv.bias)
