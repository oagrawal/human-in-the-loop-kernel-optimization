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

        torch::Tensor fused_min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor packed_weight,
            torch::Tensor bias
        );
        """

        cuda_sources = r"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>
        #include <c10/cuda/CUDAException.h>
        #include <cmath>

        // One warp handles one output spatial position. Lanes compute different
        // output channels, then reduce their biased convolution results.
        __global__ void fused_conv_min_tanh_kernel(
            const float* __restrict__ x,
            const float* __restrict__ weight_koc,
            const float* __restrict__ bias,
            float* __restrict__ out,
            int64_t cin,
            int64_t cout,
            int64_t hin,
            int64_t win,
            int64_t kh,
            int64_t kw,
            int64_t hout,
            int64_t wout,
            int64_t total
        ) {
            constexpr int warps_per_block = 4;
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int64_t pixel =
                static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;

            if (pixel >= total) {
                return;
            }

            const int64_t output_plane = hout * wout;
            const int64_t n = pixel / output_plane;
            const int64_t spatial = pixel - n * output_plane;
            const int64_t oh = spatial / wout;
            const int64_t ow = spatial - oh * wout;

            // x is contiguous in channels-last format.
            const int64_t input_base =
                (n * hin * win + oh * win + ow) * cin;

            float best = INFINITY;

            for (int64_t oc_base = 0; oc_base < cout; oc_base += 32) {
                const int64_t oc = oc_base + lane;
                float acc = 0.0f;

                if (oc < cout) {
                    for (int64_t r = 0; r < kh; ++r) {
                        for (int64_t s = 0; s < kw; ++s) {
                            const float* xp =
                                x + input_base + r * win * cin + s * cin;
                            const int64_t weight_base =
                                ((r * kw + s) * cin) * cout + oc;

                            for (int64_t c = 0; c < cin; ++c) {
                                acc = fmaf(
                                    xp[c],
                                    weight_koc[weight_base + c * cout],
                                    acc
                                );
                            }
                        }
                    }
                    acc += bias[oc];
                } else {
                    acc = INFINITY;
                }

                for (int offset = 16; offset > 0; offset >>= 1) {
                    const float other =
                        __shfl_down_sync(0xffffffff, acc, offset);
                    if (other < acc) {
                        acc = other;
                    }
                }

                if (lane == 0 && acc < best) {
                    best = acc;
                }
            }

            if (lane == 0) {
                out[pixel] = __tanhf(__tanhf(best));
            }
        }

        torch::Tensor fused_min_bias_tanh_cuda(
            torch::Tensor x,
            torch::Tensor packed_weight,
            torch::Tensor bias
        ) {
            const int64_t n = x.size(0);
            const int64_t cin = x.size(1);
            const int64_t hin = x.size(2);
            const int64_t win = x.size(3);
            const int64_t cout = packed_weight.size(0);
            const int64_t kh = packed_weight.size(2);
            const int64_t kw = packed_weight.size(3);
            const int64_t hout = hin - kh + 1;
            const int64_t wout = win - kw + 1;
            const int64_t total = n * hout * wout;

            auto out = torch::empty({n, 1, hout, wout}, x.options());

            constexpr int threads = 128;
            constexpr int warps_per_block = threads / 32;
            const int blocks = static_cast<int>(
                (total + warps_per_block - 1) / warps_per_block
            );

            fused_conv_min_tanh_kernel<<<
                blocks,
                threads,
                0,
                at::cuda::getCurrentCUDAStream().stream()
            >>>(
                x.data_ptr<float>(),
                packed_weight.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                cin,
                cout,
                hin,
                win,
                kh,
                kw,
                hout,
                wout,
                total
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return out;
        }
        """

        _EXT = load_inline(
            name="fused_conv_min_bias_tanh_ext",
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=["fused_min_bias_tanh_cuda"],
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

        # Pack weights as [kernel-position, input-channel, output-channel]
        # so each warp's output-channel loads are contiguous.
        with torch.no_grad():
            w = self.conv.weight.detach()
            packed = w.permute(2, 3, 1, 0).contiguous()
            self.conv.weight.data = packed.permute(3, 2, 0, 1)

        self.bias = nn.Parameter(torch.empty(out_channels))
        fan_in = self.conv.weight[0].numel()
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _get_extension().fused_min_bias_tanh_cuda(
            x, self.conv.weight, self.bias
        )
