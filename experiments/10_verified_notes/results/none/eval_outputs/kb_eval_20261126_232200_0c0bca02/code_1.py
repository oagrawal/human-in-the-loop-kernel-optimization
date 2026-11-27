import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void implicit_conv_tf32x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ conv_output,
    int batch,
    int in_channels,
    int out_channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int kh_size,
    int kw_size,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int64_t spatial,
    int64_t total_positions,
    int64_t k_total,
    int64_t c_tiles,
    int64_t total_tiles)
{
    // Each warp computes one independent 16x16 output tile.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t tile_id = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (tile_id >= total_tiles) {
        return;
    }

    const int64_t p_tiles = (total_positions + 15) / 16;
    const int64_t p_tile = tile_id / c_tiles;
    const int64_t c_tile = tile_id % c_tiles;
    const int64_t oc_start = c_tile * 16;
    const int64_t p_start = p_tile * 16;

    // Four sets of per-warp staging buffers: A-hi, A-lo, B-hi, B-lo,
    // and one 16x16 output tile.
    __shared__ __align__(32) float shared[4 * 768];
    float* warp_shared = shared + warp * 768;
    float* a_hi = warp_shared;
    float* a_lo = warp_shared + 128;
    float* b_hi = warp_shared + 256;
    float* b_lo = warp_shared + 384;
    float* out_tile = warp_shared + 512;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int64_t k_steps = (k_total + 7) / 8;
    for (int64_t ks = 0; ks < k_steps; ++ks) {
        const int64_t k_base = ks * 8;

        // Stage the 16x8 weight tile and the 8x16 implicit input-patch tile.
        for (int i = lane; i < 128; i += 32) {
            const int row = i >> 3;
            const int kk = i & 7;
            const int64_t oc = oc_start + row;
            const int64_t k = k_base + kk;

            float av = 0.0f;
            if (oc < out_channels && k < k_total) {
                av = weight[oc * k_total + k];
            }
            const float av_hi = __float_to_tf32(av);
            a_hi[i] = av_hi;
            a_lo[i] = av - av_hi;

            const int b_kk = i >> 4;
            const int col = i & 15;
            const int64_t bk = k_base + b_kk;
            const int64_t p = p_start + col;
            float bv = 0.0f;

            if (bk < k_total && p < total_positions) {
                const int ic = static_cast<int>(bk / (kh_size * kw_size));
                const int rem = static_cast<int>(bk % (kh_size * kw_size));
                const int ky = rem / kw_size;
                const int kx = rem % kw_size;

                const int64_t n = p / spatial;
                const int64_t pos = p % spatial;
                const int oy = static_cast<int>(pos / out_w);
                const int ox = static_cast<int>(pos % out_w);
                const int iy = oy * stride_h - pad_h + ky * dilation_h;
                const int ix = ox * stride_w - pad_w + kx * dilation_w;

                if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {
                    const int64_t input_idx =
                        ((n * in_channels + ic) * in_h + iy) * in_w + ix;
                    bv = input[input_idx];
                }
            }
            const float bv_hi = __float_to_tf32(bv);
            b_hi[i] = bv_hi;
            b_lo[i] = bv - bv_hi;
        }

        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag_hi;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag_hi;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag_lo;

        wmma::load_matrix_sync(a_frag_hi, a_hi, 8);
        wmma::load_matrix_sync(a_frag_lo, a_lo, 8);
        wmma::load_matrix_sync(b_frag_hi, b_hi, 16);
        wmma::load_matrix_sync(b_frag_lo, b_lo, 16);

        // Three TF32 tensor-core products approximate an FP32 product.
        wmma::mma_sync(acc, a_frag_hi, b_frag_hi, acc);
        wmma::mma_sync(acc, a_frag_hi, b_frag_lo, acc);
        wmma::mma_sync(acc, a_frag_lo, b_frag_hi, acc);

        __syncwarp();
    }

    wmma::store_matrix_sync(out_tile, acc, 16, wmma::mem_row_major);
    __syncwarp();

    for (int i = lane; i < 256; i += 32) {
        const int row = i >> 4;
        const int col = i & 15;
        const int64_t oc = oc_start + row;
        const int64_t p = p_start + col;
        if (oc < out_channels && p < total_positions) {
            const int64_t n = p / spatial;
            const int64_t pos = p % spatial;
            conv_output[(n * out_channels + oc) * spatial + pos] = out_tile[i];
        }
    }
}

__global__ void fused_post_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t spatial,
    int64_t total)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x
                      + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t n = idx / spatial;
    const int64_t pos = idx % spatial;
    const int64_t base = n * static_cast<int64_t>(channels) * spatial + pos;

    float minimum = input[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            input[base + static_cast<int64_t>(c) * spatial] + bias[c];
        minimum = fminf(minimum, value);
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "tensors must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1D bias");
    TORCH_CHECK(weight.size(1) == input.size(1),
                "grouped convolution is not supported");
    TORCH_CHECK(bias.size(0) == weight.size(0),
                "bias size must match output channels");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int in_h = static_cast<int>(input.size(2));
    const int in_w = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kh_size = static_cast<int>(weight.size(2));
    const int kw_size = static_cast<int>(weight.size(3));

    const int out_h =
        (in_h + 2 * pad_h - dilation_h * (kh_size - 1) - 1) / stride_h + 1;
    const int out_w =
        (in_w + 2 * pad_w - dilation_w * (kw_size - 1) - 1) / stride_w + 1;
    const int64_t spatial = static_cast<int64_t>(out_h) * out_w;
    const int64_t total_positions = static_cast<int64_t>(batch) * spatial;
    const int64_t k_total =
        static_cast<int64_t>(in_channels) * kh_size * kw_size;

    auto conv_output = torch::empty(
        {batch, out_channels, out_h, out_w}, input.options());

    const int64_t c_tiles = (out_channels + 15) / 16;
    const int64_t p_tiles = (total_positions + 15) / 16;
    const int64_t total_tiles = p_tiles * c_tiles;
    const int blocks = static_cast<int>((total_tiles + 3) / 4);

    implicit_conv_tf32x3_kernel<<<blocks, 128, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        conv_output.data_ptr<float>(),
        batch, in_channels, out_channels, in_h, in_w, out_h, out_w,
        kh_size, kw_size,
        static_cast<int>(stride_h), static_cast<int>(stride_w),
        static_cast<int>(pad_h), static_cast<int>(pad_w),
        static_cast<int>(dilation_h), static_cast<int>(dilation_w),
        spatial, total_positions, k_total, c_tiles, total_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto output = torch::empty({batch, 1, out_h, out_w}, input.options());
    const int64_t total = static_cast<int64_t>(batch) * spatial;
    constexpr int threads = 256;
    const int post_blocks = static_cast<int>((total + threads - 1) / threads);

    fused_post_kernel<<<post_blocks, threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        spatial,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_ext = load_inline(
    name="inline_tf32x3_conv_post",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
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
        return _fused_ext.fused_conv_post_cuda(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
