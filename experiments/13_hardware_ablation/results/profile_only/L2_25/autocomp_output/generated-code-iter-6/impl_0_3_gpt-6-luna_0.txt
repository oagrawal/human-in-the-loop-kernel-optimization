import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_EXT = None


def _get_extension():
    global _EXT
    if _EXT is None:
        cpp_sources = r"""
        #include <torch/extension.h>

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        );
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cmath>

        __device__ __forceinline__ void update_min(float candidate, float& v) {
            if (candidate < v) {
                v = candidate;
            }
        }

        // x has logical shape [N, C, H, W] and channels-last storage.
        __global__ void min_bias_tanh_nhwc_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t total
        ) {
            constexpr int warps_per_block = 8;
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;

            if (pixel >= total) {
                return;
            }

            const int64_t base = pixel * channels;
            // Align the input pointer to a float4 boundary for this pixel.
            const int64_t prefix = (4 - (base & 3)) & 3;
            const int64_t vector_start = prefix;
            const int64_t vector_count =
                channels > vector_start ? (channels - vector_start) / 4 : 0;

            float v = INFINITY;

            // Handle the short unaligned prefix on one lane.
            if (lane == 0) {
                const int64_t prefix_end =
                    prefix < channels ? prefix : channels;
                for (int64_t c = 0; c < prefix_end; ++c) {
                    update_min(x[base + c] + bias[c], v);
                }
            }

            // Each lane handles four adjacent channels per iteration.
            // Across a warp, each iteration covers 128 channels.
            for (int64_t i = lane; i < vector_count; i += 32) {
                const int64_t c = vector_start + i * 4;
                const float4 values =
                    *reinterpret_cast<const float4*>(x + base + c);

                update_min(values.x + bias[c],     v);
                update_min(values.y + bias[c + 1], v);
                update_min(values.z + bias[c + 2], v);
                update_min(values.w + bias[c + 3], v);
            }

            // Handle any remaining channels after the vectorized region.
            if (lane == 0) {
                const int64_t suffix_start = vector_start + vector_count * 4;
                for (int64_t c = suffix_start; c < channels; ++c) {
                    update_min(x[base + c] + bias[c], v);
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) {
                    v = other;
                }
            }

            if (lane == 0) {
                out[pixel] = __tanhf(__tanhf(v));
            }
        }

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        ) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);
            const int64_t total = n * h * w;

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;
            constexpr int warps_per_block = threads / 32;
            const int blocks = static_cast<int>(
                (total + warps_per_block - 1) / warps_per_block
            );

            min_bias_tanh_nhwc_kernel<<<
                blocks,
                threads,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                total
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_channels_last_vectorized_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_bias_tanh_cuda"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
            verbose=False,
        )
    return _EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, bias=False
        )
        self.conv.to(memory_format=torch.channels_last)

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
