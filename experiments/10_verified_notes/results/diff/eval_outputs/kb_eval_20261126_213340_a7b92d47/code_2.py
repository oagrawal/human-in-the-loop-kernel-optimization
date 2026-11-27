import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_nhwc(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

// One warp processes 16 spatial positions. It iterates over output-channel
// tiles, keeping an online minimum for each spatial position.
__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_batch,
    int in_h,
    int in_w,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int64_t xs0,
    int64_t xs1,
    int64_t xs2,
    int64_t xs3,
    int64_t ws0,
    int64_t ws1,
    int64_t ws2,
    int64_t ws3)
{
    const int lane = threadIdx.x;
    const int spatial_tile = blockIdx.x * 16;
    const int total_positions = n_batch * out_h * out_w;
    const int k_total = kernel_h * kernel_w * in_channels;
    const int spatial_per_batch = out_h * out_w;

    __shared__ __align__(32) float a_tile[16 * 8];
    __shared__ __align__(32) float b_tile[8 * 16];
    __shared__ __align__(32) float accum_tile[16 * 16];

    wmma::fragment<
        wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>
        a_frag;
    wmma::fragment<
        wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>
        b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;

    float my_min = CUDART_INF_F;

    for (int channel_base = 0;
         channel_base < out_channels;
         channel_base += 16) {
        wmma::fill_fragment(acc_frag, 0.0f);

        for (int k_base = 0; k_base < k_total; k_base += 8) {
            // Gather an implicit-im2col tile for A and the corresponding
            // filter tile for B.
            for (int idx = lane; idx < 16 * 8; idx += 32) {
                const int row = idx / 8;
                const int kk = idx - row * 8;
                const int p = spatial_tile + row;
                const int k = k_base + kk;

                float value = 0.0f;
                if (p < total_positions && k < k_total) {
                    const int batch = p / spatial_per_batch;
                    const int spatial = p - batch * spatial_per_batch;
                    const int oh = spatial / out_w;
                    const int ow = spatial - oh * out_w;

                    const int kh = k / (kernel_w * in_channels);
                    const int k_rem = k - kh * kernel_w * in_channels;
                    const int kw = k_rem / in_channels;
                    const int ic = k_rem - kw * in_channels;

                    const int ih = oh + kh;
                    const int iw = ow + kw;
                    const int64_t x_offset =
                        static_cast<int64_t>(batch) * xs0 +
                        static_cast<int64_t>(ic) * xs1 +
                        static_cast<int64_t>(ih) * xs2 +
                        static_cast<int64_t>(iw) * xs3;
                    value = x[x_offset];
                }
                a_tile[idx] = value;
            }

            for (int idx = lane; idx < 8 * 16; idx += 32) {
                const int kk = idx / 16;
                const int col = idx - kk * 16;
                const int k = k_base + kk;
                const int oc = channel_base + col;

                float value = 0.0f;
                if (k < k_total && oc < out_channels) {
                    const int kh = k / (kernel_w * in_channels);
                    const int k_rem = k - kh * kernel_w * in_channels;
                    const int kw = k_rem / in_channels;
                    const int ic = k_rem - kw * in_channels;

                    const int64_t w_offset =
                        static_cast<int64_t>(oc) * ws0 +
                        static_cast<int64_t>(ic) * ws1 +
                        static_cast<int64_t>(kh) * ws2 +
                        static_cast<int64_t>(kw) * ws3;
                    value = weight[w_offset];
                }
                b_tile[idx] = value;
            }

            __syncwarp();

            wmma::load_matrix_sync(a_frag, a_tile, 8);
            wmma::load_matrix_sync(b_frag, b_tile, 16);

            // WMMA's TF32 fragments require explicit conversion of their
            // elements to TF32 precision.
            for (int i = 0; i < a_frag.num_elements; ++i) {
                a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
            }
            for (int i = 0; i < b_frag.num_elements; ++i) {
                b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
            }

            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }

        wmma::store_matrix_sync(
            accum_tile, acc_frag, 16, wmma::mem_row_major);
        __syncwarp();

        if (lane < 16) {
            const int row = lane;
            float local_min = my_min;
            #pragma unroll
            for (int col = 0; col < 16; ++col) {
                const int oc = channel_base + col;
                if (oc < out_channels) {
                    local_min = fminf(
                        local_min,
                        accum_tile[row * 16 + col] + bias[oc]);
                }
            }
            my_min = local_min;
        }

        __syncwarp();
    }

    if (lane < 16) {
        const int p = spatial_tile + lane;
        if (p < total_positions) {
            out[p] = __tanhf(__tanhf(my_min));
        }
    }
}


torch::Tensor fused_conv_min_tanh_nhwc(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected 4D input and weight tensors and a 1D bias");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last");
    TORCH_CHECK(weight.size(1) == x.size(1),
                "input and weight channel dimensions must match");
    TORCH_CHECK(bias.numel() == weight.size(0),
                "bias size must match output channels");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int out_h = in_h - kernel_h + 1;
    const int out_w = in_w - kernel_w + 1;

    TORCH_CHECK(out_h > 0 && out_w > 0,
                "convolution kernel must fit within the input");

    auto out = torch::empty({n, 1, out_h, out_w}, x.options());
    const int total_positions = n * out_h * out_w;
    if (total_positions == 0) {
        return out;
    }

    const int blocks = (total_positions + 15) / 16;
    fused_conv_min_tanh_kernel<<<
        blocks, 32, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            in_h,
            in_w,
            channels,
            out_channels,
            kernel_h,
            kernel_w,
            out_h,
            out_w,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            weight.stride(0),
            weight.stride(1),
            weight.stride(2),
            weight.stride(3));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="fused_conv_min_tanh_tf32",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_conv_min_tanh_nhwc"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        self._fused = _get_extension()

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return self._fused.fused_conv_min_tanh_nhwc(
            x, self.conv.weight, self.conv.bias
        )
