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
        #include <cstdint>
        #include <cmath>

        __device__ __forceinline__ uint32_t float_to_ordered_key(float value) {
            const uint32_t bits = __float_as_uint(value);
            return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        }

        __device__ __forceinline__ float ordered_key_to_float(uint32_t key) {
            const uint32_t bits =
                (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
            return __uint_as_float(bits);
        }

        // x has logical shape [N, C, H, W] and channels-last storage.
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

            // This condition is warp-uniform, so participating warps remain full.
            if (pixel >= total) {
                return;
            }

            float local_min = INFINITY;
            for (int64_t c = lane; c < channels; c += 32) {
                const float candidate = x[pixel * channels + c] + bias[c];
                // NaN candidates do not update the minimum.
                if (candidate < local_min) {
                    local_min = candidate;
                }
            }

            const uint32_t key = float_to_ordered_key(local_min);
            uint32_t min_key;
            asm volatile(
                "redux.sync.min.u32 %0, %1, 0xffffffff;"
                : "=r"(min_key)
                : "r"(key)
            );

            if (lane == 0) {
                const float v = ordered_key_to_float(min_key);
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
            name="fused_min_bias_tanh_redux_sm80_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["min_bias_tanh_cuda"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_80"],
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
