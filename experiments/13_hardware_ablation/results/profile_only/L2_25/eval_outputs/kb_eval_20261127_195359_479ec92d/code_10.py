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

        // x is contiguous NCHW. Adjacent threads process adjacent spatial
        // positions, so each channel iteration issues coalesced input loads.
        __global__ void min_bias_tanh_nchw_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t spatial
        ) {
            const int64_t n = static_cast<int64_t>(blockIdx.y);
            const int64_t s =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

            if (s >= spatial) {
                return;
            }

            const int64_t image_base = n * channels * spatial;
            float v = INFINITY;

            for (int64_t c = 0; c < channels; ++c) {
                const float candidate =
                    x[image_base + c * spatial + s] + bias[c];
                if (candidate < v) {
                    v = candidate;
                }
            }

            out[n * spatial + s] = __tanhf(__tanhf(v));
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

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;
            const dim3 blocks(
                static_cast<unsigned int>((spatial + threads - 1) / threads),
                static_cast<unsigned int>(n)
            );

            min_bias_tanh_nchw_kernel<<<
                blocks,
                threads,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                spatial
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_nchw_ext",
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

        # Keep the convolution input, weights, and output in NCHW format.
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, bias=False
        )

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
