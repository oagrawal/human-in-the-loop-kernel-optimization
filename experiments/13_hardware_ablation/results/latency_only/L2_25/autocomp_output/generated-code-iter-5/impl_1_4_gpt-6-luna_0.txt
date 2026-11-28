import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_channels_last",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_min_tanh_nhwc(torch::Tensor input, torch::Tensor output);

torch::Tensor fused_post(torch::Tensor input) {
    const auto n = input.size(0);
    const auto channels = input.size(1);
    const auto h = input.size(2);
    const auto w = input.size(3);

    auto output = torch::empty({n, 1, h, w}, input.options());
    launch_fused_min_tanh_nhwc(input, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t channels,
    int64_t total_pixels) {

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    if (pixel >= total_pixels) {
        return;
    }

    float local_min = INFINITY;
    bool local_nan = false;

    // The convolution output is NHWC in memory, so lanes access adjacent
    // channels for the same pixel.
    for (int64_t c = lane; c < channels; c += 32) {
        const float value = input[pixel * channels + c];
        if (isnan(value)) {
            local_nan = true;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    const unsigned int mask = 0xffffffffu;
    const bool any_nan = (__ballot_sync(mask, local_nan) != 0);

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        if (other < local_min) {
            local_min = other;
        }
    }

    if (lane == 0) {
        const float minimum = any_nan ? nanf("") : local_min;
        output[pixel] = tanhf(tanhf(minimum));
    }
}

void launch_fused_min_tanh_nhwc(torch::Tensor input, torch::Tensor output) {
    const int64_t channels = input.size(1);
    const int64_t plane_size = input.size(2) * input.size(3);
    const int64_t total_pixels = input.size(0) * plane_size;

    constexpr int threads = 128;  // Four warps; each warp handles one pixel.
    const int64_t blocks = (total_pixels + 3) / 4;

    if (blocks == 0) {
        return;
    }

    fused_min_tanh_nhwc_kernel<<<
        static_cast<unsigned int>(blocks),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_pixels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_post"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = self.conv(x).contiguous(memory_format=torch.channels_last)
        return _fused_post.fused_post(conv_out)
