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
        #include <ATen/MemoryFormat.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda_runtime.h>
        #include <float.h>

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
            __shared__ float tile[TILE][TILE + 1];

            const int tx = threadIdx.x;
            const int ty = threadIdx.y;
            const int64_t n = blockIdx.z;
            const int64_t s0 = static_cast<int64_t>(blockIdx.x) * TILE;
            const int64_t c0 = static_cast<int64_t>(blockIdx.y) * TILE;
            const int64_t spatial = height * width;

            // Load a [channels, spatial] tile with coalesced spatial reads.
            for (int j = 0; j < TILE; j += blockDim.y) {
                const int64_t c = c0 + ty + j;
                const int64_t s = s0 + tx;
                if (c < channels && s < spatial) {
                    const int64_t ih = s / width;
                    const int64_t iw = s - ih * width;
                    tile[ty + j][tx] =
                        x[n * stride_n + c * stride_c +
                          ih * stride_h + iw * stride_w];
                }
            }
            __syncthreads();

            // Transpose the tile while writing channels-last output.
            for (int j = 0; j < TILE; j += blockDim.y) {
                const int64_t s = s0 + ty + j;
                const int64_t c = c0 + tx;
                if (s < spatial && c < channels) {
                    out[(n * spatial + s) * channels + c] =
                        tile[tx][ty + j];
                }
            }
        }

        torch::Tensor nchw_to_channels_last_cuda(torch::Tensor x) {
            const int64_t n = x.size(0);
            const int64_t c = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);

            auto out = at::empty(
                {n, c, h, w},
                x.options().memory_format(at::MemoryFormat::ChannelsLast)
            );

            constexpr int tile = 32;
            const dim3 block(tile, 8);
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
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t idx = static_cast<int64_t>(blockIdx.x) * 8 + warp;

            float value = FLT_MAX;

            if (idx < total) {
                const int64_t base = idx * channels;

                if ((channels & 3) == 0) {
                    for (int64_t c = static_cast<int64_t>(lane) * 4;
                         c < channels;
                         c += 128) {
                        const float4 xv =
                            *reinterpret_cast<const float4*>(x + base + c);
                        const float4 bv =
                            *reinterpret_cast<const float4*>(bias + c);

                        value = fminf(value, xv.x + bv.x);
                        value = fminf(value, xv.y + bv.y);
                        value = fminf(value, xv.z + bv.z);
                        value = fminf(value, xv.w + bv.w);
                    }
                } else {
                    for (int64_t c = lane; c < channels; c += 32) {
                        value = fminf(value, x[base + c] + bias[c]);
                    }
                }
            }

            constexpr unsigned mask = 0xffffffff;
            for (int offset = 16; offset > 0; offset >>= 1) {
                value = fminf(value, __shfl_down_sync(mask, value, offset));
            }

            if (lane == 0 && idx < total) {
                out[idx] = __tanhf(__tanhf(value));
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
            const int blocks = static_cast<int>((total + 7) / 8);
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
            name="fused_min_bias_tanh_tiled_input_ext",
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
        ext = _get_extension()
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = ext.nchw_to_channels_last_cuda(x)
        x = self.conv(x)
        return ext.min_bias_tanh_cuda(x, self.bias)
