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

        torch::Tensor nchw_to_channels_last_cuda(torch::Tensor x);
        torch::Tensor min_bias_tanh_cuda(torch::Tensor x, torch::Tensor bias);
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cmath>

        __global__ void nchw_to_channels_last_kernel(
            const float* __restrict__ x,
            float* __restrict__ out,
            int64_t channels,
            int64_t height,
            int64_t width,
            int64_t stride_n,
            int64_t stride_c,
            int64_t stride_h,
            int64_t stride_w
        ) {
            constexpr int TILE = 32;
            constexpr int BLOCK_ROWS = 8;
            __shared__ float tile[TILE][TILE + 1];

            const int tx = threadIdx.x;
            const int ty = threadIdx.y;
            const int64_t n = blockIdx.z;
            const int64_t spatial = height * width;
            const int64_t s_base = static_cast<int64_t>(blockIdx.x) * TILE;
            const int64_t c_base = static_cast<int64_t>(blockIdx.y) * TILE;

            // Load spatially contiguous input elements into a shared-memory tile.
            for (int j = 0; j < TILE; j += BLOCK_ROWS) {
                const int64_t s = s_base + tx;
                const int64_t c = c_base + ty + j;
                if (s < spatial && c < channels) {
                    const int64_t h = s / width;
                    const int64_t w = s - h * width;
                    tile[ty + j][tx] =
                        x[n * stride_n + c * stride_c +
                          h * stride_h + w * stride_w];
                }
            }
            __syncthreads();

            // Transpose the tile while writing contiguous channels-last output.
            for (int j = 0; j < TILE; j += BLOCK_ROWS) {
                const int64_t s = s_base + ty + j;
                const int64_t c = c_base + tx;
                if (s < spatial && c < channels) {
                    out[(n * spatial + s) * channels + c] = tile[tx][ty + j];
                }
            }
        }

        torch::Tensor nchw_to_channels_last_cuda(torch::Tensor x) {
            const int64_t n = x.size(0);
            const int64_t c = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);

            auto out = torch::empty(
                {n, c, h, w},
                x.options().memory_format(torch::MemoryFormat::ChannelsLast)
            );

            constexpr int tile = 32;
            constexpr int block_rows = 8;
            const dim3 block(tile, block_rows);
            const dim3 grid(
                static_cast<unsigned int>((h * w + tile - 1) / tile),
                static_cast<unsigned int>((c + tile - 1) / tile),
                static_cast<unsigned int>(n)
            );

            nchw_to_channels_last_kernel<<<
                grid, block, 0, at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                out.data_ptr<float>(),
                c, h, w,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }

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

            float v = INFINITY;

            if ((channels & 3) == 0) {
                const int64_t vectors_per_pixel = channels / 4;
                const float4* x4 = reinterpret_cast<const float4*>(
                    x + pixel * channels
                );
                const float4* b4 = reinterpret_cast<const float4*>(bias);

                for (int64_t i = lane; i < vectors_per_pixel; i += 32) {
                    const float4 xv = x4[i];
                    const float4 bv = b4[i];

                    float candidate = xv.x + bv.x;
                    if (candidate < v) v = candidate;
                    candidate = xv.y + bv.y;
                    if (candidate < v) v = candidate;
                    candidate = xv.z + bv.z;
                    if (candidate < v) v = candidate;
                    candidate = xv.w + bv.w;
                    if (candidate < v) v = candidate;
                }
            } else {
                for (int64_t c = lane; c < channels; c += 32) {
                    const float candidate = x[pixel * channels + c] + bias[c];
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
            name="fused_min_bias_tanh_tiled_layout_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=[
                "nchw_to_channels_last_cuda",
                "min_bias_tanh_cuda",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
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
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = _get_extension().nchw_to_channels_last_cuda(x)
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
