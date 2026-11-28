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

        torch::Tensor min_bias_tanh_cuda(torch::Tensor x, torch::Tensor bias);
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cfloat>

        // Each warp reduces the channels for one output pixel. A warp processes
        // multiple pixels per block to keep the number of blocks manageable.
        __global__ void min_bias_tanh_channels_last_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t spatial,
            int64_t total
        ) {
            constexpr int PIXELS_PER_WARP = 16;
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int warps_per_block = blockDim.x >> 5;
            const int64_t pixels_per_block =
                static_cast<int64_t>(warps_per_block) * PIXELS_PER_WARP;

            for (int iter = 0; iter < PIXELS_PER_WARP; ++iter) {
                const int64_t idx =
                    static_cast<int64_t>(blockIdx.x) * pixels_per_block +
                    static_cast<int64_t>(warp) * PIXELS_PER_WARP + iter;

                if (idx < total) {
                    const int64_t n = idx / spatial;
                    const int64_t p = idx - n * spatial;
                    const int64_t pixel_base = (n * spatial + p) * channels;

                    float v = FLT_MAX;
                    for (int64_t c = lane; c < channels; c += 32) {
                        const float candidate = x[pixel_base + c] + bias[c];
                        if (candidate < v) {
                            v = candidate;
                        }
                    }

                    constexpr unsigned mask = 0xffffffffu;
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        const float other = __shfl_down_sync(mask, v, offset);
                        if (other < v) {
                            v = other;
                        }
                    }

                    if (lane == 0) {
                        out[idx] = tanhf(tanhf(v));
                    }
                }
            }
        }

        torch::Tensor min_bias_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t h = x.size(2);
            const int64_t w = x.size(3);
            const int64_t spatial = h * w;
            const int64_t total = n * spatial;

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;
            constexpr int pixels_per_block = (threads / 32) * 16;
            const int blocks = static_cast<int>(
                (total + pixels_per_block - 1) / pixels_per_block
            );

            min_bias_tanh_channels_last_kernel<<<
                blocks,
                threads,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                spatial,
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

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, bias=False
        )
        self.conv.weight.data = self.conv.weight.data.contiguous(
            memory_format=torch.channels_last
        )

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
