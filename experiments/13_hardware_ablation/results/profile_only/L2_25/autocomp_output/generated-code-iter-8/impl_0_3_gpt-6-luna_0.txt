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
            int64_t total,
            int subgroup_width,
            bool use_vec4
        ) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int subwarps_per_warp = 32 / subgroup_width;
            const int subgroup_id = lane / subgroup_width;
            const int local_lane = lane & (subgroup_width - 1);

            const int64_t outputs_per_block =
                static_cast<int64_t>(blockDim.x / 32) * subwarps_per_warp;
            const int64_t idx =
                static_cast<int64_t>(blockIdx.x) * outputs_per_block +
                static_cast<int64_t>(warp) * subwarps_per_warp +
                subgroup_id;

            float value = FLT_MAX;

            if (idx < total) {
                const int64_t base = idx * channels;

                if (use_vec4) {
                    const int64_t vector_count = channels / 4;
                    for (int64_t v = local_lane; v < vector_count;
                         v += subgroup_width) {
                        const float4 xv =
                            *reinterpret_cast<const float4*>(x + base + v * 4);
                        const float4 bv =
                            *reinterpret_cast<const float4*>(bias + v * 4);

                        value = fminf(value, xv.x + bv.x);
                        value = fminf(value, xv.y + bv.y);
                        value = fminf(value, xv.z + bv.z);
                        value = fminf(value, xv.w + bv.w);
                    }
                } else {
                    for (int64_t c = local_lane; c < channels;
                         c += subgroup_width) {
                        value = fminf(value, x[base + c] + bias[c]);
                    }
                }
            }

            const unsigned subgroup_mask =
                subgroup_width == 32
                    ? 0xffffffffu
                    : (((1u << subgroup_width) - 1u)
                       << (lane & ~(subgroup_width - 1)));

            for (int offset = subgroup_width >> 1; offset > 0; offset >>= 1) {
                value = fminf(
                    value,
                    __shfl_down_sync(
                        subgroup_mask, value, offset, subgroup_width
                    )
                );
            }

            if (local_lane == 0 && idx < total) {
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
            const bool use_vec4 = (channels % 4) == 0;

            const int64_t work_items =
                use_vec4 ? channels / 4 : channels;
            int subgroup_width = 1;
            while (subgroup_width < work_items && subgroup_width < 32) {
                subgroup_width <<= 1;
            }

            auto out = torch::empty({n, 1, h, w}, x.options());

            constexpr int threads = 256;
            const int64_t outputs_per_block =
                static_cast<int64_t>(threads / 32) *
                (32 / subgroup_width);
            const int blocks = static_cast<int>(
                (total + outputs_per_block - 1) / outputs_per_block
            );

            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            min_bias_tanh_nhwc_kernel<<<blocks, threads, 0, stream>>>(
                x.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                channels,
                total,
                subgroup_width,
                use_vec4
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return out;
        }
        """

        _EXT = load_inline(
            name="fused_min_bias_tanh_subwarp_ext",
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
