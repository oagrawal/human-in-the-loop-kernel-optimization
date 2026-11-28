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

        __global__ void min_bias_tanh_nhwc_kernel(
            const float* __restrict__ x,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t channels,
            int64_t total
        ) {
            extern __shared__ float shared_bias[];

            // Cooperatively load the bias once per block.
            for (int64_t c = threadIdx.x; c < channels; c += blockDim.x) {
                shared_bias[c] = bias[c];
            }
            __syncthreads();

            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * 8 + warp;

            float value = FLT_MAX;
            if (idx < total) {
                const int64_t base = idx * channels;
                for (int64_t c = lane; c < channels; c += 32) {
                    value = fminf(value, x[base + c] + shared_bias[c]);
                }
            }

            constexpr unsigned mask = 0xffffffff;
            for (int offset = 16; offset > 0; offset >>= 1) {
                value = fminf(value, __shfl_down_sync(mask, value, offset));
            }

            if (lane == 0 && idx < total) {
                out[idx] = tanhf(tanhf(value));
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
            const size_t shared_bytes =
                static_cast<size_t>(channels) * sizeof(float);

            if (shared_bytes > 48 * 1024) {
                C10_CUDA_CHECK(cudaFuncSetAttribute(
                    min_bias_tanh_nhwc_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(shared_bytes)
                ));
            }

            min_bias_tanh_nhwc_kernel<<<
                blocks,
                threads,
                shared_bytes,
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
            name="fused_min_bias_tanh_shared_bias_ext",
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
        self.conv.to(memory_format=torch.channels_last)

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x)
        return _get_extension().min_bias_tanh_cuda(x, self.bias)
