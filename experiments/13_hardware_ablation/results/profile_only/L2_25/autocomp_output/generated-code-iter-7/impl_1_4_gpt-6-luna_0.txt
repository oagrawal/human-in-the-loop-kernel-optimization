import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_EXTENSIONS = {}


def _get_extension(channels):
    channels = int(channels)
    if channels not in _EXTENSIONS:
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
        #include <cstdint>

        #define SPECIALIZED_CHANNELS __SPECIALIZED_CHANNELS__

        __global__ void min_bias_tanh_nhwc_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t total
        ) {
            constexpr int warps_per_block = 8;
            constexpr int64_t channels = SPECIALIZED_CHANNELS;

            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;

            if (pixel >= total) {
                return;
            }

            const int64_t pixel_base = pixel * channels;
            float v = INFINITY;

            if constexpr ((channels & 1) == 0) {
                constexpr int64_t vector_end = (channels / 64) * 64;

                #pragma unroll 4
                for (int64_t c = 0; c < vector_end; c += 64) {
                    const float2 xv =
                        reinterpret_cast<const float2*>(x + pixel_base + c)[lane];
                    const float2 bv =
                        reinterpret_cast<const float2*>(bias + c)[lane];

                    const float candidate0 = xv.x + bv.x;
                    const float candidate1 = xv.y + bv.y;
                    if (candidate0 < v) v = candidate0;
                    if (candidate1 < v) v = candidate1;
                }

                #pragma unroll
                for (int64_t c = vector_end + lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) v = candidate;
                }
            } else {
                #pragma unroll 4
                for (int64_t c = lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) v = candidate;
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) v = other;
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
                total
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        cuda_sources = cuda_sources.replace(
            "__SPECIALIZED_CHANNELS__", str(channels)
        )

        _EXTENSIONS[channels] = load_inline(
            name=f"min_bias_tanh_channels_{channels}_specialized_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_bias_tanh_cuda"],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
            with_cuda=True,
            verbose=False,
        )

    return _EXTENSIONS[channels]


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

        self._min_bias_tanh_ext = _get_extension(out_channels)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        return self._min_bias_tanh_ext.min_bias_tanh_cuda(x, self.bias)
