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
        #include <float.h>

        __global__ void min_bias_tanh_nchw_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t height,
            int64_t width,
            int64_t total,
            int64_t stride_n,
            int64_t stride_c,
            int64_t stride_h,
            int64_t stride_w,
            bool spatial_contiguous
        ) {
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

            if (idx >= total) {
                return;
            }

            const int64_t spatial = height * width;
            const int64_t batch = idx / spatial;
            const int64_t pos = idx - batch * spatial;

            float value = FLT_MAX;
            if (spatial_contiguous) {
                const int64_t base = batch * stride_n + pos;
                for (int64_t c = 0; c < channels; ++c) {
                    value = fminf(value, x[base + c * stride_c] + bias[c]);
                }
            } else {
                const int64_t h = pos / width;
                const int64_t w = pos - h * width;
                const int64_t base =
                    batch * stride_n + h * stride_h + w * stride_w;
                for (int64_t c = 0; c < channels; ++c) {
                    value = fminf(value, x[base + c * stride_c] + bias[c]);
                }
            }

            out[idx] = __tanhf(__tanhf(value));
        }

        torch::Tensor min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor bias
        ) {
            const int64_t n = x.size(0);
            const int64_t channels = x.size(1);
            const int64_t height = x.size(2);
            const int64_t width = x.size(3);
            const int64_t total = n * height * width;

            auto out = at::empty({n, 1, height, width}, x.options());

            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            const bool spatial_contiguous =
                x.stride(3) == 1 && x.stride(2) == width;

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
                height,
                width,
                total,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                x.stride(3),
                spatial_contiguous
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="min_bias_tanh_nchw_ext",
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
