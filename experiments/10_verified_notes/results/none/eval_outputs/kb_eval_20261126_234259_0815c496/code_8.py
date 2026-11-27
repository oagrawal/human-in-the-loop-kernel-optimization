import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor implicit_gemm_tf32_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>

using namespace nvcuda;

__global__ void implicit_gemm_tf32_conv_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int out_height,
    int out_width,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    long long total_rows,
    long long total_tiles,
    int row_tiles,
    int channel_tiles)
{
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int TILE_K = 8;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long tile_id =
        static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;

    if (tile_id >= total_tiles) {
        return;
    }

    const int row_tile = static_cast<int>(tile_id / channel_tiles);
    const int channel_tile = static_cast<int>(tile_id % channel_tiles);
    const long long row_start = static_cast<long long>(row_tile) * TILE_M;
    const int channel_start = channel_tile * TILE_N;

    __shared__ __align__(32) float a_shared[WARPS_PER_BLOCK][TILE_M * TILE_K];
    __shared__ __align__(32) float b_shared[WARPS_PER_BLOCK][TILE_K * TILE_N];
    __shared__ __align__(32) float c_shared[WARPS_PER_BLOCK][TILE_M * TILE_N];

    wmma::fragment<wmma::matrix_a, TILE_M, TILE_N, TILE_K,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_M, TILE_N, TILE_K,
                   wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_M, TILE_N, TILE_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    const int reduction_size = in_channels * kernel_h * kernel_w;
    const int output_spatial = out_height * out_width;

    for (int reduction_start = 0;
         reduction_start < reduction_size;
         reduction_start += TILE_K) {
        for (int i = lane; i < TILE_M * TILE_K; i += 32) {
            const int m = i / TILE_K;
            const int kk = i % TILE_K;
            const long long row = row_start + m;
            const int k = reduction_start + kk;
            float value = 0.0f;

            if (row < total_rows && k < reduction_size) {
                const int n = static_cast<int>(row / output_spatial);
                const int spatial = static_cast<int>(row % output_spatial);
                const int oy = spatial / out_width;
                const int ox = spatial % out_width;

                const int kernel_spatial = kernel_h * kernel_w;
                const int ic = k / kernel_spatial;
                const int kernel_pos = k % kernel_spatial;
                const int ky = kernel_pos / kernel_w;
                const int kx = kernel_pos % kernel_w;

                const int iy = oy * stride_h - pad_h + ky * dilation_h;
                const int ix = ox * stride_w - pad_w + kx * dilation_w;

                if (iy >= 0 && iy < in_height && ix >= 0 && ix < in_width) {
                    const long long input_offset =
                        ((static_cast<long long>(n) * in_channels + ic) *
                             in_height +
                         iy) *
                            in_width +
                        ix;
                    value = input[input_offset];
                }
            }
            a_shared[warp_id][i] = __float_to_tf32(value);
        }

        for (int i = lane; i < TILE_K * TILE_N; i += 32) {
            const int kk = i / TILE_N;
            const int n = i % TILE_N;
            const int k = reduction_start + kk;
            float value = 0.0f;

            if (k < reduction_size && channel_start + n < out_channels) {
                const int kernel_spatial = kernel_h * kernel_w;
                const int ic = k / kernel_spatial;
                const int kernel_pos = k % kernel_spatial;
                const long long weight_offset =
                    ((static_cast<long long>(channel_start + n) * in_channels +
                      ic) *
                         kernel_h +
                     kernel_pos / kernel_w) *
                        kernel_w +
                    kernel_pos % kernel_w;
                value = weight[weight_offset];
            }
            b_shared[warp_id][i] = __float_to_tf32(value);
        }

        __syncwarp();
        wmma::load_matrix_sync(a_frag, a_shared[warp_id], TILE_K);
        wmma::load_matrix_sync(b_frag, b_shared[warp_id], TILE_N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(
        c_shared[warp_id], c_frag, TILE_N, wmma::mem_row_major);
    __syncwarp();

    for (int i = lane; i < TILE_M * TILE_N; i += 32) {
        const int m = i / TILE_N;
        const int n = i % TILE_N;
        const long long row = row_start + m;
        const int out_channel = channel_start + n;

        if (row < total_rows && out_channel < out_channels) {
            const int batch_index = static_cast<int>(row / output_spatial);
            const int spatial = static_cast<int>(row % output_spatial);
            const long long output_offset =
                (static_cast<long long>(batch_index) * out_channels +
                 out_channel) *
                    output_spatial +
                spatial;
            output[output_offset] = c_shared[warp_id][i];
        }
    }
}

__global__ void bias_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    long long total)
{
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int spatial = height * width;
    const long long batch_idx = idx / spatial;
    const int pixel_idx = static_cast<int>(idx % spatial);

    float m0 = FLT_MAX;
    float m1 = FLT_MAX;
    float m2 = FLT_MAX;
    float m3 = FLT_MAX;

    int c = 0;
    #pragma unroll 4
    for (; c + 3 < channels; c += 4) {
        const long long base =
            (batch_idx * channels + c) * spatial + pixel_idx;
        m0 = fminf(m0, conv[base] + bias[c]);
        m1 = fminf(m1, conv[base + spatial] + bias[c + 1]);
        m2 = fminf(m2, conv[base + 2 * spatial] + bias[c + 2]);
        m3 = fminf(m3, conv[base + 3 * spatial] + bias[c + 3]);
    }

    float tail = FLT_MAX;
    for (; c < channels; ++c) {
        const long long offset =
            (batch_idx * channels + c) * spatial + pixel_idx;
        tail = fminf(tail, conv[offset] + bias[c]);
    }

    float value = fminf(fminf(m0, m1), fminf(m2, m3));
    value = fminf(value, tail);
    out[idx] = tanhf(tanhf(value));
}

torch::Tensor implicit_gemm_tf32_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                    weight.scalar_type() == torch::kFloat32,
                "input and weight must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "input and weight must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4,
                "input and weight must be 4D");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int in_height = static_cast<int>(input.size(2));
    const int in_width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int out_height =
        (in_height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) /
            stride_h +
        1;
    const int out_width =
        (in_width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) /
            stride_w +
        1;

    auto output = torch::empty(
        {batch, out_channels, out_height, out_width}, input.options());

    const long long total_rows =
        static_cast<long long>(batch) * out_height * out_width;
    const int row_tiles = static_cast<int>((total_rows + 15) / 16);
    const int channel_tiles = (out_channels + 15) / 16;
    const long long total_tiles =
        static_cast<long long>(row_tiles) * channel_tiles;
    constexpr int warps_per_block = 4;
    const int blocks =
        static_cast<int>((total_tiles + warps_per_block - 1) /
                         warps_per_block);

    implicit_gemm_tf32_conv_kernel<<<
        blocks, warps_per_block * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        in_channels,
        in_height,
        in_width,
        out_channels,
        kernel_h,
        kernel_w,
        out_height,
        out_width,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        total_rows,
        total_tiles,
        row_tiles,
        channel_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    bias_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="implicit_gemm_tf32_conv_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["implicit_gemm_tf32_conv_cuda", "fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        y = _ext.implicit_gemm_tf32_conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
