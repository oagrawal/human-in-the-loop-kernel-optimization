import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = load_inline(
    name="tf32_implicit_gemm_min_tanh_ext",
    cpp_sources=r"""
#include <torch/extension.h>

torch::Tensor tf32_implicit_gemm_conv_cuda(torch::Tensor x, torch::Tensor weight);
torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tf32_implicit_gemm_conv", &tf32_implicit_gemm_conv_cuda);
    m.def("fused_min_tanh", &fused_min_tanh_cuda);
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void tf32_implicit_gemm_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int n_batches,
    int in_channels,
    int in_h,
    int in_w,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int64_t total_positions,
    int64_t reduction_size,
    int64_t tiles_per_position) {
    // Each warp computes one 16x16 output tile.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t tile_id = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t total_tiles =
        static_cast<int64_t>((out_channels + 15) / 16) * tiles_per_position;
    const bool tile_valid = tile_id < total_tiles;

    const int64_t channel_tile = tile_valid ? tile_id / tiles_per_position : 0;
    const int64_t position_tile = tile_valid ? tile_id % tiles_per_position : 0;
    const int channel_start = static_cast<int>(channel_tile * 16);
    const int64_t position_start = position_tile * 16;

    __shared__ __align__(32) float a_hi[4 * 16 * 8];
    __shared__ __align__(32) float a_res[4 * 16 * 8];
    __shared__ __align__(32) float b_hi[4 * 16 * 8];
    __shared__ __align__(32) float b_res[4 * 16 * 8];
    __shared__ __align__(32) float accum_out[4 * 16 * 16];

    const int a_base = warp * 16 * 8;
    const int b_base = warp * 16 * 8;
    const int c_base = warp * 16 * 16;

    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_hi_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_res_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::col_major> b_hi_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::col_major> b_res_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int64_t kernel_area = static_cast<int64_t>(kernel_h) * kernel_w;
    const int64_t output_plane = static_cast<int64_t>(out_h) * out_w;

    for (int64_t k_start = 0; k_start < reduction_size; k_start += 8) {
        // A is the [output_channel, reduction] weight tile, row-major.
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            const int row = idx / 8;
            const int kk = idx & 7;
            const int oc = channel_start + row;
            const int64_t k = k_start + kk;

            float value = 0.0f;
            if (tile_valid && oc < out_channels && k < reduction_size) {
                value = weight[static_cast<int64_t>(oc) * reduction_size + k];
            }
            const float hi = __float_to_tf32(value);
            a_hi[a_base + idx] = hi;
            a_res[a_base + idx] = value - hi;
        }

        // B is the [reduction, output_position] patch tile, column-major.
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            const int col = idx / 8;
            const int kk = idx & 7;
            const int64_t k = k_start + kk;
            const int64_t pos = position_start + col;

            float value = 0.0f;
            if (tile_valid && pos < total_positions && k < reduction_size) {
                const int batch = static_cast<int>(pos / output_plane);
                const int64_t spatial = pos % output_plane;
                const int oy = static_cast<int>(spatial / out_w);
                const int ox = static_cast<int>(spatial % out_w);

                const int in_channel = static_cast<int>(k / kernel_area);
                const int64_t kernel_offset = k % kernel_area;
                const int ky = static_cast<int>(kernel_offset / kernel_w);
                const int kx = static_cast<int>(kernel_offset % kernel_w);

                const int64_t input_offset =
                    ((static_cast<int64_t>(batch) * in_channels + in_channel) *
                         in_h +
                     (oy + ky)) *
                        in_w +
                    (ox + kx);
                value = x[input_offset];
            }
            const float hi = __float_to_tf32(value);
            b_hi[b_base + idx] = hi;
            b_res[b_base + idx] = value - hi;
        }

        __syncthreads();

        wmma::load_matrix_sync(a_hi_frag, a_hi + a_base, 8);
        wmma::load_matrix_sync(a_res_frag, a_res + a_base, 8);
        wmma::load_matrix_sync(b_hi_frag, b_hi + b_base, 8);
        wmma::load_matrix_sync(b_res_frag, b_res + b_base, 8);

        // (A_hi + A_res)(B_hi + B_res), omitting the tiny residual*residual term.
        wmma::mma_sync(acc, a_hi_frag, b_hi_frag, acc);
        wmma::mma_sync(acc, a_res_frag, b_hi_frag, acc);
        wmma::mma_sync(acc, a_hi_frag, b_res_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(
        accum_out + c_base, acc, 16, wmma::mem_row_major);
    __syncthreads();

    for (int idx = lane; idx < 16 * 16; idx += 32) {
        const int row = idx / 16;
        const int col = idx & 15;
        const int oc = channel_start + row;
        const int64_t pos = position_start + col;

        if (tile_valid && oc < out_channels && pos < total_positions) {
            const int batch = static_cast<int>(pos / output_plane);
            const int64_t spatial = pos % output_plane;
            const int64_t output_offset =
                (static_cast<int64_t>(batch) * out_channels + oc) *
                    output_plane +
                spatial;
            out[output_offset] = accum_out[c_base + idx];
        }
    }
}

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t plane,
    int64_t total) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t batch = idx / plane;
    const int64_t spatial = idx % plane;
    const int64_t base = batch * channels * plane + spatial;

    float value = x[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float candidate =
            x[base + static_cast<int64_t>(c) * plane] + bias[c];
        value = fminf(value, candidate);
    }
    out[idx] = tanhf(tanhf(value));
}

torch::Tensor tf32_implicit_gemm_conv_cuda(
    torch::Tensor x,
    torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weight");

    const int64_t n = x.size(0);
    const int64_t in_channels = x.size(1);
    const int64_t in_h = x.size(2);
    const int64_t in_w = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(weight.size(1) == in_channels,
                "input channels must match convolution weight");
    TORCH_CHECK(in_h >= kernel_h && in_w >= kernel_w,
                "kernel must fit inside the input");

    const int64_t out_h = in_h - kernel_h + 1;
    const int64_t out_w = in_w - kernel_w + 1;
    const int64_t total_positions = n * out_h * out_w;
    const int64_t reduction_size = in_channels * kernel_h * kernel_w;
    const int64_t tiles_per_position = (total_positions + 15) / 16;
    const int64_t total_tiles =
        ((out_channels + 15) / 16) * tiles_per_position;

    auto out = torch::empty(
        {n, out_channels, out_h, out_w}, x.options());

    if (total_tiles > 0) {
        const int blocks = static_cast<int>((total_tiles + 3) / 4);
        tf32_implicit_gemm_conv_kernel<<<
            blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            out.data_ptr<float>(),
            static_cast<int>(n),
            static_cast<int>(in_channels),
            static_cast<int>(in_h),
            static_cast<int>(in_w),
            static_cast<int>(out_channels),
            static_cast<int>(kernel_h),
            static_cast<int>(kernel_w),
            static_cast<int>(out_h),
            static_cast<int>(out_w),
            total_positions,
            reduction_size,
            tiles_per_position);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

torch::Tensor fused_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1),
                "bias size must match channels");

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t plane = h * w;
    const int64_t total = n * plane;

    auto out = torch::empty({n, 1, h, w}, x.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        plane,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
""",
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        conv_out = _ext.tf32_implicit_gemm_conv(
            x, self.conv.weight.contiguous()
        )
        return _ext.fused_min_tanh(conv_out, self.conv.bias.contiguous())
