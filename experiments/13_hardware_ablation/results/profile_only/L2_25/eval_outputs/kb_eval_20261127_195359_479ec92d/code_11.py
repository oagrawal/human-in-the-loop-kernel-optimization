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

        // Input has logical shape [N, C, H, W] and channels-last storage.
        // Four warps cooperate on each pixel; eight warps process two pixels
        // per block.
        __global__ void min_bias_tanh_cooperative_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t total
        ) {
            constexpr int warps_per_block = 8;
            constexpr int warps_per_pixel = 4;

            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int pixel_group = warp / warps_per_pixel;
            const int warp_in_pixel = warp % warps_per_pixel;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * 2 + pixel_group;

            float v = INFINITY;

            if (pixel < total) {
                const int64_t pixel_base = pixel * channels;

                if ((channels & 1) == 0) {
                    // Each warp handles 64-channel segments. Four warps cover
                    // 256 channels per iteration, using aligned float2 loads.
                    for (int64_t c = warp_in_pixel * 64 + lane * 2;
                         c < channels;
                         c += 256) {
                        float a;
                        float b;
                        if (c + 1 < channels) {
                            const float2 xv =
                                reinterpret_cast<const float2*>(
                                    x + pixel_base + c
                                )[0];
                            const float2 bv =
                                reinterpret_cast<const float2*>(bias + c)[0];
                            a = xv.x + bv.x;
                            b = xv.y + bv.y;
                        } else {
                            a = x[pixel_base + c] + bias[c];
                            b = INFINITY;
                        }
                        if (a < v) v = a;
                        if (b < v) v = b;
                    }
                } else {
                    // Odd channel counts may misalign pixel bases for float2.
                    for (int64_t c = warp_in_pixel * 32 + lane;
                         c < channels;
                         c += 128) {
                        const float candidate =
                            x[pixel_base + c] + bias[c];
                        if (candidate < v) v = candidate;
                    }
                }
            }

            // Reduce within each warp.
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) v = other;
            }

            __shared__ float warp_min[warps_per_block];
            if (lane == 0) {
                warp_min[warp] = v;
            }
            __syncthreads();

            // Reduce the four warp minima assigned to this pixel.
            v = (lane < warps_per_pixel)
                ? warp_min[pixel_group * warps_per_pixel + lane]
                : INFINITY;
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) v = other;
            }

            if (lane == 0 && pixel < total) {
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
            const int64_t blocks = (total + 1) / 2;

            min_bias_tanh_cooperative_kernel<<<
                static_cast<int>(blocks),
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
            name="cooperative_min_bias_tanh_ext",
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
