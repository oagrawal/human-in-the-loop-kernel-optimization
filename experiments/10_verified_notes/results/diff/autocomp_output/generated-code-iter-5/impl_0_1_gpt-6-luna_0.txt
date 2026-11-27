import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int64_t total_positions
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t position =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (position >= total_positions) return;

    const int64_t spatial_size = static_cast<int64_t>(height) * width;
    const int64_t batch_idx = position / spatial_size;
    const int64_t spatial_idx = position - batch_idx * spatial_size;
    const int64_t base = (batch_idx * spatial_size + spatial_idx) * channels;

    float min_val = INFINITY;
    int has_nan = 0;

    // Both conv + base and bias are 16-byte aligned when base is a
    // multiple of four floats. Otherwise, use scalar accesses for safety.
    if ((base & 3) == 0) {
        const int vector_count = channels / 4;
        for (int v = lane; v < vector_count; v += 32) {
            const int c = 4 * v;
            const float4 cv =
                *reinterpret_cast<const float4*>(conv + base + c);
            const float4 bv =
                *reinterpret_cast<const float4*>(bias + c);

            const float values[4] = {
                cv.x + bv.x, cv.y + bv.y, cv.z + bv.z, cv.w + bv.w
            };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (isnan(values[i])) {
                    has_nan = 1;
                } else {
                    min_val = fminf(min_val, values[i]);
                }
            }
        }

        const int tail_start = 4 * vector_count;
        if (lane == 0) {
            for (int c = tail_start; c < channels; ++c) {
                const float value = conv[base + c] + bias[c];
                if (isnan(value)) {
                    has_nan = 1;
                } else {
                    min_val = fminf(min_val, value);
                }
            }
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            const float value = conv[base + c] + bias[c];
            if (isnan(value)) {
                has_nan = 1;
            } else {
                min_val = fminf(min_val, value);
            }
        }
    }

    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, min_val, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);
        min_val = fminf(min_val, other_min);
        has_nan |= other_nan;
    }

    if (lane == 0) {
        if (has_nan) {
            min_val = nanf("");
        }
        out[position] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int64_t total_positions =
        static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    c10::cuda::CUDAGuard device_guard(conv.device());
    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_positions + warps_per_block - 1) / warps_per_block
    );

    fused_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        total_positions
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_post = load_inline(
    name="fused_conv_min_two_tanh_channels_last_vectorized",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_post.fused_min_tanh_cuda(conv, self.conv.bias)
