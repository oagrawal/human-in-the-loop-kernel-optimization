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

            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

            // Encourage repeated bias loads to remain in the persisting L2 cache.
            cudaStreamAttrValue access_policy{};
            access_policy.accessPolicyWindow.base_ptr = bias.data_ptr<float>();
            access_policy.accessPolicyWindow.num_bytes =
                static_cast<size_t>(bias.numel()) * sizeof(float);
            access_policy.accessPolicyWindow.hitRatio = 1.0;
            access_policy.accessPolicyWindow.hitProp =
                cudaAccessPropertyPersisting;
            access_policy.accessPolicyWindow.missProp =
                cudaAccessPropertyStreaming;
            C10_CUDA_CHECK(cudaStreamSetAttribute(
                stream,
                cudaStreamAttributeAccessPolicyWindow,
                &access_policy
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
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            // Restore the stream's default access-policy window.
            cudaStreamAttrValue default_policy{};
            default_policy.accessPolicyWindow.base_ptr = nullptr;
            default_policy.accessPolicyWindow.num_bytes = 0;
            default_policy.accessPolicyWindow.hitRatio = 0.0;
            default_policy.accessPolicyWindow.hitProp =
                cudaAccessPropertyNormal;
            default_policy.accessPolicyWindow.missProp =
                cudaAccessPropertyNormal;
            C10_CUDA_CHECK(cudaStreamSetAttribute(
                stream,
                cudaStreamAttributeAccessPolicyWindow,
                &default_policy
            ));

            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_channels_last_vec4_persisting_bias_ext",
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
