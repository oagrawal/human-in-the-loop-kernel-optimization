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
        #include <cuda_runtime.h>
        #include <float.h>

        // Each block handles 32 contiguous spatial positions. Its four warps
        // process separate subsets of channels, then combine their minima.
        __global__ void min_bias_tanh_nchw_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t spatial,
            int64_t total
        ) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 32 + lane;

            float value = FLT_MAX;
            if (idx < total) {
                const int64_t batch = idx / spatial;
                const int64_t pos = idx - batch * spatial;
                const int64_t base = batch * channels * spatial + pos;

                for (int64_t c = warp; c < channels; c += 4) {
                    value = fminf(value, x[base + c * spatial] + bias[c]);
                }
            }

            __shared__ float partial[4][32];
            partial[warp][lane] = value;
            __syncthreads();

            if (warp == 0 && idx < total) {
                float result = FLT_MAX;
                result = fminf(result, partial[0][lane]);
                result = fminf(result, partial[1][lane]);
                result = fminf(result, partial[2][lane]);
                result = fminf(result, partial[3][lane]);
                out[idx] = __tanhf(__tanhf(result));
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
            const int64_t spatial = h * w;
            const int64_t total = n * spatial;

            auto out = torch::empty({n, 1, h, w}, x.options());
            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

            constexpr int threads = 128;
            const int blocks = static_cast<int>((total + 31) / 32);
            min_bias_tanh_nchw_kernel<<<blocks, threads, 0, stream>>>(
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
            name="fused_min_bias_tanh_nchw_ext",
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
