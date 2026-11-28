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
        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        );
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda_runtime.h>
        #include <float.h>

        // A 32x32 spatial/channel tile is transposed through shared memory.
        // Loads are coalesced along the input spatial dimension; stores are
        // coalesced along the output channel dimension.
        __global__ void nchw_to_channels_last_tiled_kernel(
            const float* __restrict__ x,
            float* __restrict__ out,
            int64_t channels,
            int64_t height,
            int64_t width,
            int64_t stride_n,
            int64_t stride_c,
            int64_t stride_h,
            int64_t stride_w,
            bool linear_spatial
        ) {
            const int tx = threadIdx.x;
            const int ty = threadIdx.y;
            const int64_t n = blockIdx.z;
            const int64_t spatial_base =
                static_cast<int64_t>(blockIdx.x) * 32;
            const int64_t channel_base =
                static_cast<int64_t>(blockIdx.y) * 32;
            const int64_t spatial_size = height * width;

            __shared__ float tile[32][33];

            // Each warp reads consecutive spatial positions for a channel.
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int local_c = ty + k * 8;
                const int64_t c = channel_base + local_c;
                const int64_t s = spatial_base + tx;

                float value = 0.0f;
                if (c < channels && s < spatial_size) {
                    int64_t input_offset =
                        n * stride_n + c * stride_c;
                    if (linear_spatial) {
                        input_offset += s * stride_w;
                    } else {
                        const int64_t h = s / width;
                        const int64_t w = s - h * width;
                        input_offset += h * stride_h + w * stride_w;
                    }
                    value = x[input_offset];
                }
                tile[tx][local_c] = value;
            }

            __syncthreads();

            // After the shared-memory transpose, each warp writes consecutive
            // channels in the channels-last output.
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int local_s = ty + k * 8;
                const int64_t s = spatial_base + local_s;
                const int64_t c = channel_base + tx;

                if (s < spatial_size && c < channels) {
                    out[n * spatial_size * channels +
                        s * channels + c] = tile[local_s][tx];
                }
            }
        }

        torch::Tensor nchw_to_channels_last_cuda(torch::Tensor x) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t height = x.size(2);
            const int64_t width = x.size(3);

            // No data movement is needed when the input already has the
            // requested layout.
            if (x.is_contiguous(at::MemoryFormat::ChannelsLast)) {
                return x;
            }

            auto out = at::empty(
                {n, channels, height, width},
                x.options().memory_format(at::MemoryFormat::ChannelsLast)
            );

            const bool linear_spatial =
                x.stride(2) == width * x.stride(3);

            const dim3 block(32, 8);
            const dim3 grid(
                static_cast<unsigned int>((height * width + 31) / 32),
                static_cast<unsigned int>((channels + 31) / 32),
                static_cast<unsigned int>(n)
            );

            nchw_to_channels_last_tiled_kernel<<<
                grid,
                block,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                height,
                width,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                x.stride(3),
                linear_spatial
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
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 8 + warp;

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
            name="tiled_layout_convert_min_bias_tanh_ext",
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
        x = ext.nchw_to_channels_last_cuda(x)
        x = self.conv(x)
        return ext.min_bias_tanh_cuda(x, self.bias)
