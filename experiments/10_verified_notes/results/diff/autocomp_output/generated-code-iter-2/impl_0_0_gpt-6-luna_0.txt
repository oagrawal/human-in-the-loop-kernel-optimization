import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight);
torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

namespace wmma = nvcuda::wmma;

constexpr int TILE_M = 128;
constexpr int TILE_N = 64;
constexpr int TILE_K = 8;

__global__ void implicit_conv_tf32x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int reduction_size,
    int64_t total_positions) {

    // Each CTA computes 128 positions by 64 output channels.
    __shared__ float a_hi[TILE_M * TILE_K];
    __shared__ float a_lo[TILE_M * TILE_K];
    __shared__ float b_hi[TILE_K * TILE_N];
    __shared__ float b_lo[TILE_K * TILE_N];
    __shared__ float accum_tile[TILE_M * TILE_N];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    const int64_t position_base = static_cast<int64_t>(blockIdx.x) * TILE_M;
    const int channel_base = static_cast<int>(blockIdx.y) * TILE_N;
    const int64_t plane_size = static_cast<int64_t>(out_h) * out_w;
    const int64_t input_plane = static_cast<int64_t>(height) * width;
    const int kernel_area = kernel_h * kernel_w;

    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_frag_hi;
    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a_frag_lo;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b_frag_hi;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b_frag_lo;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;

    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < reduction_size; k_base += TILE_K) {
        // Stage A as [positions, K]. Map adjacent threads to adjacent positions
        // to make input reads coalesced across the spatial dimension.
        for (int idx = tid; idx < TILE_M * TILE_K; idx += blockDim.x) {
            const int row = idx % TILE_M;
            const int k_local = idx / TILE_M;
            const int k = k_base + k_local;
            const int64_t pos = position_base + row;

            float hi = 0.0f;
            float lo = 0.0f;
            if (k < reduction_size && pos < total_positions) {
                const int64_t batch = pos / plane_size;
                const int64_t spatial = pos - batch * plane_size;
                const int oy = static_cast<int>(spatial / out_w);
                const int ox = static_cast<int>(spatial - static_cast<int64_t>(oy) * out_w);

                const int ic = k / kernel_area;
                const int kernel_offset = k - ic * kernel_area;
                const int ky = kernel_offset / kernel_w;
                const int kx = kernel_offset - ky * kernel_w;

                const int64_t input_offset =
                    ((batch * in_channels + ic) * height + oy + ky) * width + ox + kx;
                const float value = input[input_offset];
                hi = __float_to_tf32(value);
                lo = __float_to_tf32(value - hi);
            }

            const int dst = row * TILE_K + k_local;
            a_hi[dst] = hi;
            a_lo[dst] = lo;
        }

        // Stage B as [K, output channels].
        for (int idx = tid; idx < TILE_K * TILE_N; idx += blockDim.x) {
            const int k_local = idx / TILE_N;
            const int n_local = idx % TILE_N;
            const int k = k_base + k_local;
            const int oc = channel_base + n_local;

            float hi = 0.0f;
            float lo = 0.0f;
            if (k < reduction_size && oc < out_channels) {
                const float value = weight[static_cast<int64_t>(oc) * reduction_size + k];
                hi = __float_to_tf32(value);
                lo = __float_to_tf32(value - hi);
            }

            const int dst = k_local * TILE_N + n_local;
            b_hi[dst] = hi;
            b_lo[dst] = lo;
        }

        __syncthreads();

        const float* a_ptr_hi = a_hi + warp_m * 16 * TILE_K;
        const float* a_ptr_lo = a_lo + warp_m * 16 * TILE_K;
        const float* b_ptr_hi = b_hi + warp_n * 16;
        const float* b_ptr_lo = b_lo + warp_n * 16;

        wmma::load_matrix_sync(a_frag_hi, a_ptr_hi, TILE_K);
        wmma::load_matrix_sync(a_frag_lo, a_ptr_lo, TILE_K);
        wmma::load_matrix_sync(b_frag_hi, b_ptr_hi, TILE_N);
        wmma::load_matrix_sync(b_frag_lo, b_ptr_lo, TILE_N);

        // Residual-corrected TF32 product:
        // (A_hi + A_lo)(B_hi + B_lo) ~= A_hi*B_hi + A_lo*B_hi + A_hi*B_lo.
        wmma::mma_sync(acc_frag, a_frag_hi, b_frag_hi, acc_frag);
        wmma::mma_sync(acc_frag, a_frag_lo, b_frag_hi, acc_frag);
        wmma::mma_sync(acc_frag, a_frag_hi, b_frag_lo, acc_frag);

        __syncthreads();
    }

    float* tile_ptr = accum_tile + warp_m * 16 * TILE_N + warp_n * 16;
    wmma::store_matrix_sync(tile_ptr, acc_frag, TILE_N, wmma::mem_row_major);
    __syncthreads();

    // Convert the CTA tile from [positions, channels] into NCHW output layout.
    for (int idx = tid; idx < TILE_M * TILE_N; idx += blockDim.x) {
        const int row = idx / TILE_N;
        const int n_local = idx % TILE_N;
        const int64_t pos = position_base + row;
        const int oc = channel_base + n_local;

        if (pos < total_positions && oc < out_channels) {
            const int64_t batch = pos / plane_size;
            const int64_t spatial = pos - batch * plane_size;
            const int64_t dst =
                batch * out_channels * plane_size +
                static_cast<int64_t>(oc) * plane_size + spatial;
            output[dst] = accum_tile[idx];
        }
    }
}

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t plane_size,
    int channels) {
    const int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= total_positions) {
        return;
    }

    const int64_t batch = pos / plane_size;
    const int64_t spatial = pos - batch * plane_size;
    const int64_t base = batch * channels * plane_size + spatial;

    float minimum = raw[base] + bias[0];
    bool has_nan = isnan(minimum);

    for (int c = 1; c < channels; ++c) {
        const float value = raw[base + static_cast<int64_t>(c) * plane_size] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else if (value < minimum) {
            minimum = value;
        }
    }

    const float result = has_nan ? nanf("") : minimum;
    out[pos] = tanhf(tanhf(result));
}

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight) {
    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch_size = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int out_h = height - kernel_h + 1;
    const int out_w = width - kernel_w + 1;
    const int reduction_size = in_channels * kernel_h * kernel_w;
    const int64_t plane_size = static_cast<int64_t>(out_h) * out_w;
    const int64_t total_positions = static_cast<int64_t>(batch_size) * plane_size;

    auto raw = torch::empty(
        {batch_size, out_channels, out_h, out_w}, input.options());

    const dim3 block(1024);
    const dim3 grid(
        static_cast<unsigned int>((total_positions + TILE_M - 1) / TILE_M),
        static_cast<unsigned int>((out_channels + TILE_N - 1) / TILE_N));

    implicit_conv_tf32x3_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        raw.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        out_channels,
        kernel_h,
        kernel_w,
        out_h,
        out_w,
        reduction_size,
        total_positions);

    return raw;
}

torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    c10::cuda::CUDAGuard device_guard(raw.device());

    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t plane_size = height * width;
    const int64_t total_positions = batch * plane_size;

    auto out = torch::empty({batch, 1, height, width}, raw.options());

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);
    reduce_bias_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        plane_size,
        channels);

    return out;
}
"""

_cuda_module = load_inline(
    name="implicit_tf32x3_conv_postprocess",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    """Convolution followed by channel-wise minimum and two tanh operations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _cuda_module.conv_cuda(x, self.conv.weight)
        return _cuda_module.postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
