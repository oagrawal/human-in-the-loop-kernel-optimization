import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_postprocess_cpp = r"""
torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t plane_size,
    int channels,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w,
    int64_t width) {
    constexpr int warps_per_block = 8;
    constexpr int positions_per_warp = 16;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    // Each warp reduces the channels for one spatial position at a time.
    // Consecutive lanes access consecutive channels in channels-last storage.
    #pragma unroll
    for (int i = 0; i < positions_per_warp; ++i) {
        const int64_t pos =
            static_cast<int64_t>(blockIdx.x) * warps_per_block * positions_per_warp
            + static_cast<int64_t>(warp) * positions_per_warp + i;

        float minimum = INFINITY;
        int has_nan = 0;

        if (pos < total_positions) {
            const int64_t batch = pos / plane_size;
            const int64_t spatial = pos - batch * plane_size;
            const int64_t h = spatial / width;
            const int64_t w = spatial - h * width;
            const int64_t base =
                batch * stride_n + h * stride_h + w * stride_w;

            for (int c = lane; c < channels; c += 32) {
                const float value = raw[base + static_cast<int64_t>(c) * stride_c]
                                  + bias[c];
                has_nan |= isnan(value);
                minimum = fminf(minimum, value);
            }
        }

        constexpr unsigned mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_min = __shfl_down_sync(mask, minimum, offset);
            const int other_nan = __shfl_down_sync(mask, has_nan, offset);
            minimum = fminf(minimum, other_min);
            has_nan |= other_nan;
        }

        if (lane == 0 && pos < total_positions) {
            const float result = has_nan ? nanf("") : minimum;
            out[pos] = tanhf(tanhf(result));
        }
    }
}

torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    c10::cuda::CUDAGuard device_guard(raw.device());

    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t plane_size = height * width;
    const int64_t total_positions = batch * plane_size;

    auto out = torch::empty({batch, 1, height, width}, raw.options());

    constexpr int threads = 256;
    constexpr int positions_per_block = 8 * 16;
    const int blocks = static_cast<int>(
        (total_positions + positions_per_block - 1) / positions_per_block);

    reduce_bias_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        plane_size,
        channels,
        raw.stride(0),
        raw.stride(1),
        raw.stride(2),
        raw.stride(3),
        width);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_postprocess_module = load_inline(
    name="fused_bias_min_tanh_channels_last_optimized",
    cpp_sources=_postprocess_cpp,
    cuda_sources=_postprocess_cuda,
    functions=["postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.weight.data = self.conv.weight.data.contiguous(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        raw = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _postprocess_module.postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
