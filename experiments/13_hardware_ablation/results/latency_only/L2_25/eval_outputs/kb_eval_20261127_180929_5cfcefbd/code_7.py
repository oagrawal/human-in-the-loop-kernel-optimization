import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_channels_last",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output);

torch::Tensor fused_post(torch::Tensor input) {
    const auto n = input.size(0);
    const auto h = input.size(2);
    const auto w = input.size(3);

    auto output = torch::empty({n, 1, h, w}, input.options());
    launch_fused_min_tanh(input, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t channels,
    int64_t plane_size) {

    constexpr int warps_per_block = 8;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    if (pixel >= plane_size) {
        return;
    }

    // Logical NCHW input with channels-last physical storage.
    const int64_t batch = static_cast<int64_t>(blockIdx.y);
    const int64_t base = (batch * plane_size + pixel) * channels;

    float local_min = CUDART_INF_F;
    int nan_seen = 0;

    for (int64_t c = lane; c < channels; c += 32) {
        const float value = input[base + c];
        if (isnan(value)) {
            nan_seen = 1;
        } else if (value < local_min) {
            local_min = value;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, nan_seen, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        nan_seen |= other_nan;
    }

    if (lane == 0) {
        const int64_t output_idx = batch * plane_size + pixel;
        output[output_idx] = nan_seen
            ? nanf("")
            : tanhf(tanhf(local_min));
    }
}

void launch_fused_min_tanh(torch::Tensor input, torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t plane_size = input.size(2) * input.size(3);

    constexpr int warps_per_block = 8;
    constexpr int threads = warps_per_block * 32;
    const dim3 blocks(
        static_cast<unsigned int>((plane_size + warps_per_block - 1) /
                                  warps_per_block),
        static_cast<unsigned int>(n));

    fused_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        plane_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_post"],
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
        return _fused_post.fused_post(self.conv(x))
