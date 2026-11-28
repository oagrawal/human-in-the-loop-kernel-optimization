import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor fused_conv_post_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>

using namespace nvcuda;

__global__ void implicit_conv_tf32x3_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ conv_out,
    int batch,
    int height,
    int width,
    int out_channels,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int in_per_group,
    int out_per_group,
    int groups,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int x_s0,
    int x_s1,
    int x_s2,
    int x_s3) {

    constexpr int M = 16;
    constexpr int N = 16;
    constexpr int K_TILE = 8;

    const int tid = threadIdx.x;
    const int positions_per_batch = out_h * out_w;
    const int total_positions = batch * positions_per_batch;
    const int k_total = in_per_group * kernel_h * kernel_w;
    const int n_tiles_per_group = (out_per_group + N - 1) / N;

    const int position_tile = blockIdx.x;
    const int group_and_n_tile = blockIdx.y;
    const int group = group_and_n_tile / n_tiles_per_group;
    const int n_tile = group_and_n_tile % n_tiles_per_group;

    __shared__ __align__(32) float a_hi[M * K_TILE];
    __shared__ __align__(32) float a_lo[M * K_TILE];
    __shared__ __align__(32) float b_hi[K_TILE * N];
    __shared__ __align__(32) float b_lo[K_TILE * N];
    __shared__ __align__(32) float accum_tile[M * N];

    wmma::fragment<wmma::matrix_a, M, N, K_TILE,
                   wmma::precision::tf32, wmma::row_major> a_hi_frag;
    wmma::fragment<wmma::matrix_a, M, N, K_TILE,
                   wmma::precision::tf32, wmma::row_major> a_lo_frag;
    wmma::fragment<wmma::matrix_b, M, N, K_TILE,
                   wmma::precision::tf32, wmma::row_major> b_hi_frag;
    wmma::fragment<wmma::matrix_b, M, N, K_TILE,
                   wmma::precision::tf32, wmma::row_major> b_lo_frag;
    wmma::fragment<wmma::accumulator, M, N, K_TILE, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < k_total; k_base += K_TILE) {
        for (int i = tid; i < M * K_TILE; i += 32) {
            const int row = i / K_TILE;
            const int k_inner = i % K_TILE;
            const int position = position_tile * M + row;
            const int k = k_base + k_inner;

            float value = 0.0f;
            if (position < total_positions && k < k_total) {
                const int batch_idx = position / positions_per_batch;
                const int output_pos = position % positions_per_batch;
                const int oh = output_pos / out_w;
                const int ow = output_pos % out_w;

                const int kernel_area = kernel_h * kernel_w;
                const int input_channel = k / kernel_area;
                const int kernel_pos = k % kernel_area;
                const int kh = kernel_pos / kernel_w;
                const int kw = kernel_pos % kernel_w;

                const int ih = oh * stride_h - pad_h + kh * dilation_h;
                const int iw = ow * stride_w - pad_w + kw * dilation_w;

                if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                    const int input_channel_global =
                        group * in_per_group + input_channel;
                    const int input_offset =
                        batch_idx * x_s0 +
                        input_channel_global * x_s1 +
                        ih * x_s2 +
                        iw * x_s3;
                    value = x[input_offset];
                }
            }

            const float hi = __float_to_tf32(value);
            a_hi[i] = hi;
            a_lo[i] = __float_to_tf32(value - hi);
        }

        for (int i = tid; i < K_TILE * N; i += 32) {
            const int k_inner = i / N;
            const int n_inner = i % N;
            const int k = k_base + k_inner;
            const int output_channel_in_group = n_tile * N + n_inner;

            float value = 0.0f;
            if (k < k_total && output_channel_in_group < out_per_group) {
                const int output_channel =
                    group * out_per_group + output_channel_in_group;
                value = weight[output_channel * k_total + k];
            }

            const float hi = __float_to_tf32(value);
            b_hi[i] = hi;
            b_lo[i] = __float_to_tf32(value - hi);
        }

        __syncthreads();

        wmma::load_matrix_sync(a_hi_frag, a_hi, K_TILE);
        wmma::load_matrix_sync(a_lo_frag, a_lo, K_TILE);
        wmma::load_matrix_sync(b_hi_frag, b_hi, N);
        wmma::load_matrix_sync(b_lo_frag, b_lo, N);

        // Three TF32 products capture the leading terms of the FP32 product.
        wmma::mma_sync(acc_frag, a_hi_frag, b_hi_frag, acc_frag);
        wmma::mma_sync(acc_frag, a_lo_frag, b_hi_frag, acc_frag);
        wmma::mma_sync(acc_frag, a_hi_frag, b_lo_frag, acc_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(accum_tile, acc_frag, N, wmma::mem_row_major);
    __syncthreads();

    for (int i = tid; i < M * N; i += 32) {
        const int row = i / N;
        const int col = i % N;
        const int position = position_tile * M + row;
        const int output_channel_in_group = n_tile * N + col;

        if (position < total_positions &&
            output_channel_in_group < out_per_group) {
            const int batch_idx = position / positions_per_batch;
            const int output_pos = position % positions_per_batch;
            const int oh = output_pos / out_w;
            const int ow = output_pos % out_w;
            const int output_channel =
                group * out_per_group + output_channel_in_group;

            const int output_offset =
                ((batch_idx * out_channels + output_channel) * out_h + oh)
                * out_w + ow;
            conv_out[output_offset] = accum_tile[i];
        }
    }
}

__global__ void postprocess_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int total,
    int channels,
    int spatial_size) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int batch_idx = idx / spatial_size;
    const int spatial_idx = idx - batch_idx * spatial_size;
    const int base = batch_idx * channels * spatial_size + spatial_idx;

    float min_val = conv_out[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value = conv_out[base + c * spatial_size] + bias[c];
        if (isnan(value)) {
            min_val = value;
            break;
        }
        if (value < min_val) {
            min_val = value;
        }
    }

    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_conv_post_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups) {

    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32 tensors");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
                "weight and bias must be contiguous");
    TORCH_CHECK(groups > 0, "groups must be positive");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int in_per_group = static_cast<int>(weight.size(1));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(in_channels == in_per_group * groups,
                "input channels do not match weight and groups");
    TORCH_CHECK(out_channels % groups == 0,
                "output channels must be divisible by groups");

    const int out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int out_per_group = out_channels / groups;
    const int total_positions = batch * out_h * out_w;

    auto conv_out = torch::empty(
        {batch, out_channels, out_h, out_w}, x.options());
    auto out = torch::empty(
        {batch, 1, out_h, out_w}, x.options());

    const int position_tiles = (total_positions + 15) / 16;
    const int n_tiles_per_group = (out_per_group + 15) / 16;

    implicit_conv_tf32x3_kernel<<<
        dim3(position_tiles, groups * n_tiles_per_group),
        32, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            conv_out.data_ptr<float>(),
            batch,
            height,
            width,
            out_channels,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            in_per_group,
            out_per_group,
            groups,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            static_cast<int>(x.stride(0)),
            static_cast<int>(x.stride(1)),
            static_cast<int>(x.stride(2)),
            static_cast<int>(x.stride(3)));

    const int spatial_size = out_h * out_w;
    const int total = batch * spatial_size;
    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    postprocess_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        out_channels,
        spatial_size);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="implicit_conv_tf32x3_postprocess",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["fused_conv_post_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_ops.fused_conv_post_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
