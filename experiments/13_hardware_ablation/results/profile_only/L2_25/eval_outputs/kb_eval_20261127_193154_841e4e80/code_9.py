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
        #include <float.h>

        __global__ void transpose_nchw_to_channels_last_kernel(
            const float* __restrict__ input,
            float* __restrict__ output,
            int64_t channels,
            int64_t height,
            int64_t width,
            int64_t spatial,
            int64_t stride_n,
            int64_t stride_c,
            int64_t stride_h,
            int64_t stride_w,
            bool spatial_contiguous
        ) {
            __shared__ float tile[32][33];

            const int tx = threadIdx.x;
            const int ty = threadIdx.y;
            const int64_t batch = blockIdx.z;
            const int64_t s_in = static_cast<int64_t>(blockIdx.x) * 32 + tx;

            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const int64_t c_in =
                    static_cast<int64_t>(blockIdx.y) * 32 + ty + j;

                if (c_in < channels && s_in < spatial) {
                    int64_t input_offset;
                    if (spatial_contiguous) {
                        input_offset =
                            batch * stride_n + c_in * stride_c + s_in;
                    } else {
                        const int64_t h = s_in / width;
                        const int64_t w = s_in - h * width;
                        input_offset =
                            batch * stride_n + c_in * stride_c +
                            h * stride_h + w * stride_w;
                    }
                    tile[ty + j][tx] = input[input_offset];
                }
            }

            __syncthreads();

            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const int64_t s_out =
                    static_cast<int64_t>(blockIdx.x) * 32 + ty + j;
                const int64_t c_out =
                    static_cast<int64_t>(blockIdx.y) * 32 + tx;

                if (s_out < spatial && c_out < channels) {
                    const int64_t output_offset =
                        batch * spatial * channels + s_out * channels + c_out;
                    output[output_offset] = tile[tx][ty + j];
                }
            }
        }

        torch::Tensor nchw_to_channels_last_cuda(torch::Tensor x) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t height = x.size(2);
            const int64_t width = x.size(3);
            const int64_t spatial = height * width;

            if (x.is_contiguous(c10::MemoryFormat::ChannelsLast)) {
                return x;
            }

            auto output = at::empty(
                {n, channels, height, width},
                x.options().memory_format(c10::MemoryFormat::ChannelsLast)
            );

            const bool spatial_contiguous =
                x.stride(3) == 1 && x.stride(2) == width;

            const dim3 block(32, 8);
            const dim3 grid(
                static_cast<unsigned int>((spatial + 31) / 32),
                static_cast<unsigned int>((channels + 31) / 32),
                static_cast<unsigned int>(n)
            );

            transpose_nchw_to_channels_last_kernel<<<
                grid, block, 0, at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                output.data_ptr<float>(),
                channels,
                height,
                width,
                spatial,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                x.stride(3),
                spatial_contiguous
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return output;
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

                if ((channels & 1) == 0) {
                    // For even channel counts, each pair is naturally aligned.
                    for (int64_t c = static_cast<int64_t>(lane) * 2;
                         c + 1 < channels;
                         c += 64) {
                        const float2 xv =
                            *reinterpret_cast<const float2*>(x + base + c);
                        const float2 bv =
                            *reinterpret_cast<const float2*>(bias + c);
                        const float pair_min =
                            fminf(xv.x + bv.x, xv.y + bv.y);
                        value = fminf(value, pair_min);
                    }
                } else {
                    // Odd channel counts can make successive NHWC rows
                    // misaligned for float2, so load their pairs scalarly.
                    for (int64_t c = static_cast<int64_t>(lane) * 2;
                         c + 1 < channels;
                         c += 64) {
                        const float v0 = x[base + c] + bias[c];
                        const float v1 = x[base + c + 1] + bias[c + 1];
                        value = fminf(value, fminf(v0, v1));
                    }

                    if (lane == 0) {
                        const int64_t tail = channels - 1;
                        value = fminf(value, x[base + tail] + bias[tail]);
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

            auto out = at::empty({n, 1, h, w}, x.options());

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
            name="fused_min_bias_tanh_channels_last_ext",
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
        x = _get_extension().nchw_to_channels_last_cuda(x)
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
