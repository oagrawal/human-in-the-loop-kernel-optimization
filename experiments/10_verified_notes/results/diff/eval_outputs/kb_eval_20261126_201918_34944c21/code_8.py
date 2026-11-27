import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor fused_conv_min_tanh_cuda(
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
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>

using namespace nvcuda;

// Computes one 16x16 output tile. The grid's z dimension selects the group,
// so each A tile uses the input channels belonging to that group.
__global__ void implicit_gemm_tf32x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ matrix_out,
    int in_channels,
    int in_h,
    int in_w,
    int out_channels,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups,
    int64_t total_positions)
{
    const int tile_m = static_cast<int>(blockIdx.x) * 16;
    const int tile_n = static_cast<int>(blockIdx.y) * 16;
    const int group = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const int in_channels_per_group = in_channels / groups;
    const int out_channels_per_group = out_channels / groups;
    const int reduction_size = in_channels_per_group * kernel_h * kernel_w;

    __shared__ __align__(32) float a_hi[16 * 8];
    __shared__ __align__(32) float a_lo[16 * 8];
    __shared__ __align__(32) float b_hi[8 * 16];
    __shared__ __align__(32) float b_lo[8 * 16];
    __shared__ __align__(32) float c_tile[16 * 16];

    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_hi_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_lo_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b_hi_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b_lo_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_hi_hi;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_hi_lo;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_lo_hi;

    wmma::fill_fragment(acc_hi_hi, 0.0f);
    wmma::fill_fragment(acc_hi_lo, 0.0f);
    wmma::fill_fragment(acc_lo_hi, 0.0f);

    const int spatial_size = out_h * out_w;
    const int filter_spatial = kernel_h * kernel_w;
    const int input_channel_offset = group * in_channels_per_group;

    for (int k_base = 0; k_base < reduction_size; k_base += 8) {
        for (int i = lane; i < 16 * 8; i += 32) {
            const int row = i / 8;
            const int kk = i % 8;
            const int64_t pos = static_cast<int64_t>(tile_m + row);
            const int k = k_base + kk;
            float value = 0.0f;

            if (pos < total_positions && k < reduction_size) {
                const int n = static_cast<int>(pos / spatial_size);
                const int rem = static_cast<int>(pos - static_cast<int64_t>(n) * spatial_size);
                const int oh = rem / out_w;
                const int ow = rem % out_w;

                const int ic = k / filter_spatial;
                const int filter_idx = k % filter_spatial;
                const int ky = filter_idx / kernel_w;
                const int kx = filter_idx % kernel_w;

                const int iy = oh * stride_h - pad_h + ky * dilation_h;
                const int ix = ow * stride_w - pad_w + kx * dilation_w;

                if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {
                    const int64_t input_idx =
                        ((static_cast<int64_t>(n) * in_channels
                          + input_channel_offset + ic) * in_h + iy) * in_w + ix;
                    value = input[input_idx];
                }
            }

            const float hi = wmma::__float_to_tf32(value);
            a_hi[i] = hi;
            a_lo[i] = wmma::__float_to_tf32(value - hi);
        }

        for (int i = lane; i < 8 * 16; i += 32) {
            const int kk = i / 16;
            const int col = i % 16;
            const int k = k_base + kk;
            const int local_oc = tile_n + col;
            float value = 0.0f;

            if (k < reduction_size && local_oc < out_channels_per_group) {
                const int oc = group * out_channels_per_group + local_oc;
                const int ic = k / filter_spatial;
                const int filter_idx = k % filter_spatial;
                const int ky = filter_idx / kernel_w;
                const int kx = filter_idx % kernel_w;

                const int64_t weight_idx =
                    ((static_cast<int64_t>(oc) * in_channels_per_group + ic)
                     * kernel_h + ky) * kernel_w + kx;
                value = weight[weight_idx];
            }

            const float hi = wmma::__float_to_tf32(value);
            b_hi[i] = hi;
            b_lo[i] = wmma::__float_to_tf32(value - hi);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_hi_frag, a_hi, 8);
        wmma::load_matrix_sync(a_lo_frag, a_lo, 8);
        wmma::load_matrix_sync(b_hi_frag, b_hi, 16);
        wmma::load_matrix_sync(b_lo_frag, b_lo, 16);

        // TF32 high/low decomposition: retain the three leading product terms.
        wmma::mma_sync(acc_hi_hi, a_hi_frag, b_hi_frag, acc_hi_hi);
        wmma::mma_sync(acc_hi_lo, a_hi_frag, b_lo_frag, acc_hi_lo);
        wmma::mma_sync(acc_lo_hi, a_lo_frag, b_hi_frag, acc_lo_hi);

        __syncthreads();
    }

    for (int i = 0; i < acc_hi_hi.num_elements; ++i) {
        acc_hi_hi.x[i] += acc_hi_lo.x[i] + acc_lo_hi.x[i];
    }

    wmma::store_matrix_sync(c_tile, acc_hi_hi, 16, wmma::mem_row_major);
    __syncthreads();

    for (int i = lane; i < 16 * 16; i += 32) {
        const int row = i / 16;
        const int col = i % 16;
        const int64_t pos = static_cast<int64_t>(tile_m + row);
        const int local_oc = tile_n + col;

        if (pos < total_positions && local_oc < out_channels_per_group) {
            const int oc = group * out_channels_per_group + local_oc;
            matrix_out[pos * out_channels + oc] = c_tile[i];
        }
    }
}

__global__ void min_two_tanh_kernel(
    const float* __restrict__ matrix,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_positions)
{
    const int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= total_positions) return;

    float min_val = matrix[pos * channels] + bias[0];
    bool has_nan = isnan(min_val);

    for (int c = 1; c < channels; ++c) {
        const float value = matrix[pos * channels + c] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, value);
        }
    }

    if (has_nan) min_val = nanf("");
    output[pos] = tanhf(tanhf(min_val));
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups)
{
    c10::cuda::CUDAGuard device_guard(input.device());

    auto x = input.contiguous();
    auto w = weight.contiguous();
    auto b = bias.contiguous();

    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(w.size(0));
    const int kernel_h = static_cast<int>(w.size(2));
    const int kernel_w = static_cast<int>(w.size(3));

    const int out_h = static_cast<int>(
        (in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1);
    const int out_w = static_cast<int>(
        (in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1);
    const int64_t total_positions =
        static_cast<int64_t>(x.size(0)) * out_h * out_w;

    auto matrix = torch::empty({total_positions, out_channels}, x.options());
    auto output = torch::empty({x.size(0), 1, out_h, out_w}, x.options());

    const int out_channels_per_group = out_channels / static_cast<int>(groups);
    dim3 conv_grid(
        static_cast<unsigned int>((total_positions + 15) / 16),
        static_cast<unsigned int>((out_channels_per_group + 15) / 16),
        static_cast<unsigned int>(groups));

    implicit_gemm_tf32x3_kernel<<<
        conv_grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        matrix.data_ptr<float>(),
        in_channels,
        in_h,
        in_w,
        out_channels,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        static_cast<int>(groups),
        total_positions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);
    min_two_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        matrix.data_ptr<float>(),
        b.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        total_positions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_conv = load_inline(
    name="inline_tf32x3_conv_min_tanh_v2",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """Convolution followed by a channel-wise minimum and two tanh operations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return _fused_conv.fused_conv_min_tanh_cuda(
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
