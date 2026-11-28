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
        #include <float.h>

        // Channels-last path: one warp handles one output pixel.
        __global__ void min_bias_tanh_nhwc_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t spatial,
            int64_t total
        ) {
            const int lane = threadIdx.x & 31;
            const int warp_in_block = threadIdx.x >> 5;
            const int warps_per_block = blockDim.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * warps_per_block +
                warp_in_block;

            float v = FLT_MAX;
            if (pixel < total) {
                const int64_t n = pixel / spatial;
                const int64_t p = pixel - n * spatial;
                const int64_t base = (n * spatial + p) * channels;

                for (int64_t c = lane; c < channels; c += 32) {
                    const float candidate = x[base + c] + bias[c];
                    if (candidate < v) v = candidate;
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) v = other;
            }

            if (lane == 0 && pixel < total) {
                out[pixel] = tanhf(tanhf(v));
            }
        }

        // NCHW path: neighboring lanes process neighboring spatial positions,
        // so each channel-plane load is coalesced.
        __global__ void min_bias_tanh_nchw_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t width,
            int64_t spatial,
            int64_t total,
            int64_t stride_n,
            int64_t stride_c,
            int64_t stride_h,
            int64_t stride_w
        ) {
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (pixel >= total) return;

            const int64_t n = pixel / spatial;
            const int64_t p = pixel - n * spatial;
            const int64_t h = p / width;
            const int64_t w = p - h * width;
            const int64_t base =
                n * stride_n + h * stride_h + w * stride_w;

            float v = FLT_MAX;
            #pragma unroll 4
            for (int64_t c = 0; c < channels; ++c) {
                const float candidate = x[base + c * stride_c] + bias[c];
                if (candidate < v) v = candidate;
            }

            out[pixel] = tanhf(tanhf(v));
        }

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        ) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);
            const int64_t spatial = h * w;
            const int64_t total = n * spatial;

            auto out = torch::empty({n, 1, h, w}, x.options());
            const bool is_nhwc =
                x.is_contiguous(at::MemoryFormat::ChannelsLast);

            if (is_nhwc) {
                constexpr int threads = 128;
                constexpr int warps_per_block = threads / 32;
                const int blocks =
                    static_cast<int>((total + warps_per_block - 1) /
                                     warps_per_block);

                min_bias_tanh_nhwc_kernel<<<
                    blocks, threads, 0,
                    at::cuda::getCurrentCUDAStream().stream()
                >>>(
                    x.data_ptr<float>(),
                    bias.data_ptr<float>(),
                    out.data_ptr<float>(),
                    channels,
                    spatial,
                    total
                );
            } else {
                constexpr int threads = 256;
                const int blocks =
                    static_cast<int>((total + threads - 1) / threads);

                min_bias_tanh_nchw_kernel<<<
                    blocks, threads, 0,
                    at::cuda::getCurrentCUDAStream().stream()
                >>>(
                    x.data_ptr<float>(),
                    bias.data_ptr<float>(),
                    out.data_ptr<float>(),
                    channels,
                    w,
                    spatial,
                    total,
                    x.stride(0),
                    x.stride(1),
                    x.stride(2),
                    x.stride(3)
                );
            }

            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_layout_aware_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_bias_tanh_cuda"],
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

        # Keep the input and convolution in their existing/default layout.
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, bias=False
        )

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
