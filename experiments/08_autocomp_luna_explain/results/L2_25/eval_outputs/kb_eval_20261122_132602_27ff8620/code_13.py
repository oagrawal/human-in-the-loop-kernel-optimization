import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

torch::Tensor fused_conv_reduce(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    return fused_conv_reduce_cuda(
        input, weight, bias,
        stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w, groups);
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
#include <cstdint>

using namespace nvcuda;

__global__ void fused_conv_reduce_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int64_t batch,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups) {

    // One warp computes a 16-pixel by 16-output-channel implicit-GEMM tile.
    const int lane = threadIdx.x;
    const int lane_channel = lane & 15;
    const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * 16;

    const int in_channels_per_group = in_channels / groups;
    const int out_channels_per_group = out_channels / groups;
    const int64_t kernel_elements =
        static_cast<int64_t>(in_channels_per_group) * kernel_h * kernel_w;
    const int64_t out_spatial = out_h * out_w;

    __shared__ __align__(32) float a_tile[16 * 8];
    __shared__ __align__(32) float b_tile[8 * 16];
    __shared__ __align__(32) float result_tile[16 * 16];
    __shared__ float min_state[16];
    __shared__ int nan_state[16];

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            min_state[r] = CUDART_INF_F;
            nan_state[r] = 0;
        }
    }

    const int k_tiles = static_cast<int>((kernel_elements + 7) / 8);
    const int output_channel_tiles =
        (out_channels_per_group + 15) / 16;

    for (int group = 0; group < groups; ++group) {
        for (int channel_tile = 0;
             channel_tile < output_channel_tiles;
             ++channel_tile) {

            wmma::fragment<wmma::matrix_a, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;
            wmma::fill_fragment(acc_frag, 0.0f);

            for (int kt = 0; kt < k_tiles; ++kt) {
                // Build the input patch matrix A (pixels x reduction dimension).
                for (int idx = lane; idx < 16 * 8; idx += 32) {
                    const int row = idx / 8;
                    const int kk = idx & 7;
                    const int64_t pixel = tile_start + row;
                    const int64_t k = static_cast<int64_t>(kt) * 8 + kk;
                    float value = 0.0f;

                    if (pixel < total_pixels && k < kernel_elements) {
                        const int64_t n = pixel / out_spatial;
                        const int64_t spatial = pixel - n * out_spatial;
                        const int oy = static_cast<int>(spatial / out_w);
                        const int ox = static_cast<int>(spatial - int64_t(oy) * out_w);

                        const int kernel_area = kernel_h * kernel_w;
                        const int ic = static_cast<int>(k / kernel_area);
                        const int rem = static_cast<int>(k - int64_t(ic) * kernel_area);
                        const int ky = rem / kernel_w;
                        const int kx = rem - ky * kernel_w;

                        const int iy = oy * stride_h - pad_h + ky * dilation_h;
                        const int ix = ox * stride_w - pad_w + kx * dilation_w;

                        if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {
                            const int input_channel =
                                group * in_channels_per_group + ic;
                            const int64_t offset =
                                ((n * in_h + iy) * in_w + ix) * in_channels
                                + input_channel;
                            value = input[offset];
                        }
                    }
                    a_tile[idx] = value;
                }

                // Build the corresponding weight matrix B.
                for (int idx = lane; idx < 8 * 16; idx += 32) {
                    const int kk = idx / 16;
                    const int col = idx & 15;
                    const int64_t k = static_cast<int64_t>(kt) * 8 + kk;
                    const int local_oc = channel_tile * 16 + col;
                    float value = 0.0f;

                    if (k < kernel_elements &&
                        local_oc < out_channels_per_group) {
                        const int oc = group * out_channels_per_group + local_oc;
                        value = weight[static_cast<int64_t>(oc) *
                                           kernel_elements +
                                       k];
                    }
                    b_tile[idx] = value;
                }

                __syncwarp();

                wmma::load_matrix_sync(a_frag, a_tile, 8);
                wmma::load_matrix_sync(b_frag, b_tile, 16);

                // Explicitly round operands to TF32; accumulate in FP32.
                #pragma unroll
                for (int i = 0; i < a_frag.num_elements; ++i) {
                    a_frag.x[i] = __float_to_tf32(a_frag.x[i]);
                }
                #pragma unroll
                for (int i = 0; i < b_frag.num_elements; ++i) {
                    b_frag.x[i] = __float_to_tf32(b_frag.x[i]);
                }

                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }

            wmma::store_matrix_sync(
                result_tile, acc_frag, 16, wmma::mem_row_major);
            __syncwarp();

            // Reduce the output-channel tile for each pixel. The first
            // 16 lanes cover channels; the second half of the warp duplicates
            // that group, allowing a width-16 shuffle reduction.
            for (int row = 0; row < 16; ++row) {
                const int local_oc = channel_tile * 16 + lane_channel;
                float value = CUDART_INF_F;

                if (local_oc < out_channels_per_group) {
                    const int oc = group * out_channels_per_group + local_oc;
                    value = result_tile[row * 16 + lane_channel] + bias[oc];
                }

                const unsigned int nan_mask =
                    __ballot_sync(0xffffffff, isnan(value));

                for (int offset = 8; offset > 0; offset >>= 1) {
                    const float other =
                        __shfl_down_sync(0xffffffff, value, offset, 16);
                    value = fminf(value, other);
                }

                if (lane == 0) {
                    min_state[row] = fminf(min_state[row], value);
                    if (nan_mask & 0x0000ffffu) {
                        nan_state[row] = 1;
                    }
                }
            }

            __syncwarp();
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int64_t pixel = tile_start + row;
            if (pixel < total_pixels) {
                const float minimum = nan_state[row]
                    ? CUDART_NAN_F
                    : min_state[row];
                output[pixel] = tanhf(tanhf(minimum));
            }
        }
    }
}


torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "input, weight, and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "input, weight, and bias must be float32");
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input must be channels-last contiguous");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
                "weight and bias must be contiguous");

    const int64_t n = input.size(0);
    const int in_channels = static_cast<int>(input.size(1));
    const int64_t in_h = input.size(2);
    const int64_t in_w = input.size(3);
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int64_t out_h =
        (in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int64_t total_pixels = n * out_h * out_w;

    auto output = torch::empty({n, 1, out_h, out_w}, input.options());
    if (total_pixels == 0) {
        return output;
    }

    const int blocks = static_cast<int>((total_pixels + 15) / 16);
    fused_conv_reduce_kernel<<<
        blocks, 32, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        n,
        in_h,
        in_w,
        out_h,
        out_w,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        static_cast<int>(groups));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


_EXT = load_inline(
    name="fused_tf32_conv_reduce_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_reduce"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation
        return _EXT.fused_conv_reduce(
            x,
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
