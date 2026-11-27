import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor implicit_gemm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w);

torch::Tensor fused_post_cuda(torch::Tensor input, torch::Tensor bias);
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

__global__ void implicit_gemm_tf32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int k_total,
    int64_t spatial,
    int64_t total_m)
{
    // Four warps in each block compute four independent 16x16 output tiles.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_m = blockIdx.x * 16;
    const int tile_n = blockIdx.y * 64 + warp * 16;
    const int kernel_spatial = kernel_h * kernel_w;

    __shared__ float shared_a[16 * 32];
    // Each warp gets its own B tile, laid out as [output_channel, K].
    __shared__ float shared_b[4 * 16 * 32];
    __shared__ float shared_out[4 * 16 * 16];

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k_base = 0; k_base < k_total; k_base += 32) {
        // Do not overwrite shared tiles until all warps have finished using
        // the previous K tile.
        if (k_base != 0) {
            __syncthreads();
        }

        // A tile is shared by the four warps in this block.
        for (int t = threadIdx.x; t < 16 * 32; t += blockDim.x) {
            const int row = t / 32;
            const int kk = t % 32;
            const int64_t m = static_cast<int64_t>(tile_m + row);
            const int k = k_base + kk;
            float value = 0.0f;

            if (m < total_m && k < k_total) {
                const int64_t b = m / spatial;
                const int64_t pos = m % spatial;
                const int oy = static_cast<int>(pos / out_width);
                const int ox = static_cast<int>(pos % out_width);

                const int ic = k / kernel_spatial;
                const int rem = k % kernel_spatial;
                const int ky = rem / kernel_w;
                const int kx = rem % kernel_w;

                const int iy = oy * stride_h - pad_h + ky * dilation_h;
                const int ix = ox * stride_w - pad_w + kx * dilation_w;

                if (b < batch && iy >= 0 && iy < in_height &&
                    ix >= 0 && ix < in_width) {
                    const int64_t input_offset =
                        ((b * in_channels + ic) * in_height + iy) * in_width + ix;
                    value = input[input_offset];
                }
            }
            shared_a[t] = wmma::__float_to_tf32(value);
        }

        // Load this warp's B tile from the contiguous [out_channel, K] weights.
        float* warp_b = shared_b + warp * 16 * 32;
        for (int t = lane; t < 16 * 32; t += 32) {
            const int local_n = t / 32;
            const int kk = t % 32;
            const int out_c = tile_n + local_n;
            const int k = k_base + kk;

            float value = 0.0f;
            if (out_c < out_channels && k < k_total) {
                const int ic = k / kernel_spatial;
                const int rem = k % kernel_spatial;
                const int ky = rem / kernel_w;
                const int kx = rem % kernel_w;
                const int64_t weight_offset =
                    ((static_cast<int64_t>(out_c) * in_channels + ic) *
                         kernel_h +
                     ky) *
                        kernel_w +
                    kx;
                value = weight[weight_offset];
            }
            warp_b[t] = wmma::__float_to_tf32(value);
        }

        __syncthreads();

        // A is row-major [16, 32]. B is interpreted as column-major [32, 16],
        // which corresponds to the stored [16, 32] [out_channel, K] tile.
        for (int kk = 0; kk < 32; kk += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::col_major> b_frag;

            wmma::load_matrix_sync(a_frag, shared_a + kk, 32);
            wmma::load_matrix_sync(b_frag, warp_b + kk, 32);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
    }

    wmma::store_matrix_sync(
        shared_out + warp * 16 * 16, acc, 16, wmma::mem_row_major);
    __syncwarp();

    const float* tile_out = shared_out + warp * 16 * 16;
    for (int t = lane; t < 16 * 16; t += 32) {
        const int row = t / 16;
        const int col = t % 16;
        const int64_t m = static_cast<int64_t>(tile_m + row);
        const int out_c = tile_n + col;

        if (m < total_m && out_c < out_channels) {
            const int64_t b = m / spatial;
            const int64_t pos = m % spatial;
            const int64_t output_offset =
                (b * out_channels + out_c) * spatial + pos;
            output[output_offset] = tile_out[t];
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
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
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


torch::Tensor implicit_gemm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4,
                "expected 4D input and weight tensors");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int in_height = static_cast<int>(input.size(2));
    const int in_width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(weight.size(1) == in_channels,
                "weight input channels must match input channels");

    const int out_height =
        (in_height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_width =
        (in_width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty(
        {batch, out_channels, out_height, out_width}, input.options());

    const int k_total = in_channels * kernel_h * kernel_w;
    const int64_t spatial = static_cast<int64_t>(out_height) * out_width;
    const int64_t total_m = static_cast<int64_t>(batch) * spatial;

    if (total_m > 0 && out_channels > 0) {
        const dim3 block(128);
        const dim3 grid(
            static_cast<unsigned int>((total_m + 15) / 16),
            static_cast<unsigned int>((out_channels + 63) / 64));

        implicit_gemm_tf32_kernel<<<
            grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            in_channels,
            in_height,
            in_width,
            out_channels,
            out_height,
            out_width,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            k_total,
            spatial,
            total_m);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}


torch::Tensor fused_post_cuda(torch::Tensor input, torch::Tensor bias)
{
    TORCH_CHECK(input.is_cuda() && bias.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && bias.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && bias.dim() == 1,
                "expected a 4D input and 1D bias");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    TORCH_CHECK(bias.size(0) == channels, "bias size must match channels");

    const int64_t spatial = static_cast<int64_t>(height) * width;
    const int64_t total = static_cast<int64_t>(batch) * spatial;
    auto output = torch::empty({batch, 1, height, width}, input.options());

    if (total > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        fused_post_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial,
            total);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""


_cuda_ops = load_inline(
    name="tf32_implicit_gemm_conv_with_post",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["implicit_gemm_cuda", "fused_post_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        weight = self.conv.weight.contiguous()
        y = _cuda_ops.implicit_gemm_cuda(
            x,
            weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _cuda_ops.fused_post_cuda(y, self.conv.bias.contiguous())
