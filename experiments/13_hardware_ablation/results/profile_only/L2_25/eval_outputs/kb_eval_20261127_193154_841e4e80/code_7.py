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

        void set_persisting_l2_window_cuda(torch::Tensor weight);
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cuda_runtime.h>
        #include <algorithm>
        #include <cmath>
        #include <mutex>

        void set_persisting_l2_window_cuda(torch::Tensor weight) {
            static std::once_flag init_flag;
            static size_t window_cap = 0;

            std::call_once(init_flag, []() {
                int device = 0;
                C10_CUDA_CHECK(cudaGetDevice(&device));

                cudaDeviceProp prop;
                C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

                int max_persisting_bytes = 0;
                C10_CUDA_CHECK(cudaDeviceGetAttribute(
                    &max_persisting_bytes,
                    cudaDevAttrMaxPersistingL2CacheSize,
                    device
                ));

                // Reserve at most 16 MiB, a reasonable fraction of the A100's
                // 40 MiB L2 cache.
                constexpr size_t desired_reservation = 16ULL * 1024 * 1024;
                const size_t reservation = std::min(
                    desired_reservation,
                    static_cast<size_t>(std::max(max_persisting_bytes, 0))
                );
                C10_CUDA_CHECK(cudaDeviceSetLimit(
                    cudaLimitPersistingL2CacheSize,
                    reservation
                ));

                window_cap = std::min(
                    static_cast<size_t>(prop.accessPolicyMaxWindowSize),
                    reservation
                );
            });

            const size_t weight_bytes =
                static_cast<size_t>(weight.numel()) * weight.element_size();
            const size_t window_bytes = std::min(weight_bytes, window_cap);

            cudaStreamAttrValue attr;
            attr.accessPolicyWindow.base_ptr = weight.data_ptr();
            attr.accessPolicyWindow.num_bytes = window_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

            const auto stream =
                at::cuda::getCurrentCUDAStream(weight.get_device()).stream();
            C10_CUDA_CHECK(cudaStreamSetAttribute(
                stream,
                cudaStreamAttributeAccessPolicyWindow,
                &attr
            ));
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

            if (pixel >= total) {
                return;
            }

            const int64_t pixel_base = pixel * channels;
            float v = INFINITY;

            if ((channels & 1) == 0) {
                const int64_t vector_end = (channels / 64) * 64;

                for (int64_t c = 0; c < vector_end; c += 64) {
                    const float2 xv =
                        reinterpret_cast<const float2*>(x + pixel_base + c)[lane];
                    const float2 bv =
                        reinterpret_cast<const float2*>(bias + c)[lane];

                    const float candidate0 = xv.x + bv.x;
                    const float candidate1 = xv.y + bv.y;
                    if (candidate0 < v) {
                        v = candidate0;
                    }
                    if (candidate1 < v) {
                        v = candidate1;
                    }
                }

                for (int64_t c = vector_end + lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) {
                        v = candidate;
                    }
                }
            } else {
                for (int64_t c = lane; c < channels; c += 32) {
                    const float candidate = x[pixel_base + c] + bias[c];
                    if (candidate < v) {
                        v = candidate;
                    }
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffff, v, offset);
                if (other < v) {
                    v = other;
                }
            }

            if (lane == 0) {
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
            name="fused_min_bias_tanh_channels_last_vectorized_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=[
                "min_bias_tanh_cuda",
                "set_persisting_l2_window_cuda",
            ],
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
        ext = _get_extension()
        ext.set_persisting_l2_window_cuda(self.conv.weight)
        x = self.conv(x)
        return ext.min_bias_tanh_cuda(x, self.bias)
