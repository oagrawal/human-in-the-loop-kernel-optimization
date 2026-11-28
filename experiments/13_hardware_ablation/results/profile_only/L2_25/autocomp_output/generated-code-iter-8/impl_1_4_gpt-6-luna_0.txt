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
        #include <mutex>

        // Query the device limits and configure the persisting L2 cache once.
        int get_max_access_policy_window() {
            static std::once_flag init_flag;
            static int max_access_window = 0;

            std::call_once(init_flag, []() {
                int device = 0;
                int max_persisting_cache = 0;

                C10_CUDA_CHECK(cudaGetDevice(&device));
                C10_CUDA_CHECK(cudaDeviceGetAttribute(
                    &max_access_window,
                    cudaDevAttrMaxAccessPolicyWindowSize,
                    device
                ));
                C10_CUDA_CHECK(cudaDeviceGetAttribute(
                    &max_persisting_cache,
                    cudaDevAttrMaxPersistingL2CacheSize,
                    device
                ));
                C10_CUDA_CHECK(cudaDeviceSetLimit(
                    cudaLimitPersistingL2CacheSize,
                    static_cast<size_t>(max_persisting_cache)
                ));
            });

            return max_access_window;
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

            const int max_window = get_max_access_policy_window();
            const size_t bias_bytes =
                static_cast<size_t>(bias.numel()) * sizeof(float);
            const size_t window_bytes =
                bias_bytes < static_cast<size_t>(max_window)
                    ? bias_bytes
                    : static_cast<size_t>(max_window);

            cudaStream_t stream =
                at::cuda::getCurrentCUDAStream().stream();

            cudaStreamAttrValue policy = {};
            policy.accessPolicyWindow.base_ptr = bias.data_ptr<float>();
            policy.accessPolicyWindow.num_bytes = window_bytes;
            policy.accessPolicyWindow.hitRatio = 1.0f;
            policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

            C10_CUDA_CHECK(cudaStreamSetAttribute(
                stream,
                cudaStreamAttributeAccessPolicyWindow,
                &policy
            ));

            constexpr int threads = 256;
            const int blocks = static_cast<int>((total + 7) / 8);
            min_bias_tanh_nhwc_kernel<<<
                blocks,
                threads,
                0,
                stream
            >>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                total
            );

            // Clear the window so it does not affect later work on this stream.
            cudaStreamAttrValue reset_policy = {};
            C10_CUDA_CHECK(cudaStreamSetAttribute(
                stream,
                cudaStreamAttributeAccessPolicyWindow,
                &reset_policy
            ));

            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_channels_last_vec4_ext",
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
