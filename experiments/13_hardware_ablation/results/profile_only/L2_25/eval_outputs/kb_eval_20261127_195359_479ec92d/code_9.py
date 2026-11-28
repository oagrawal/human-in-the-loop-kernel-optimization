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

            const int64_t pixel_base = pixel * channels;
            float v = INFINITY;

            // Each warp iteration loads 128 channels using aligned float4 accesses.
            if (channels >= 128 && (channels & 3) == 0) {
                const int64_t vector_end = (channels / 128) * 128;
                float v0 = INFINITY;
                float v1 = INFINITY;
                float v2 = INFINITY;
                float v3 = INFINITY;

                for (int64_t c = 0; c < vector_end; c += 128) {
                    const float4 xv =
                        reinterpret_cast<const float4*>(x + pixel_base + c)[lane];
                    const float4 bv =
                        reinterpret_cast<const float4*>(bias + c)[lane];

                    const float a = xv.x + bv.x;
                    const float b = xv.y + bv.y;
                    const float d = xv.z + bv.z;
                    const float e = xv.w + bv.w;

                    if (a < v0) v0 = a;
                    if (b < v1) v1 = b;
                    if (d < v2) v2 = d;
                    if (e < v3) v3 = e;
                }

                if (v0 < v) v = v0;
                if (v1 < v) v = v1;
                if (v2 < v) v = v2;
                if (v3 < v) v = v3;

                for (int64_t c = vector_end + lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) v = candidate;
                }
            } else if ((channels & 1) == 0) {
                const int64_t vector_end = (channels / 64) * 64;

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

                for (int64_t c = vector_end + lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) v = candidate;
                }
            } else {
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
            name="fused_min_bias_tanh_float4_ext",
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
