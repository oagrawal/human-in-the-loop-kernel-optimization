import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_implicit_conv_cpp = r"""
torch::Tensor implicit_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_implicit_conv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <float.h>

using namespace nvcuda;

__device__ __forceinline__ float tf32_round(float value) {
    return __float_to_tf32(value);
}

__global__ void implicit_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch,
    int height,
    int width,
    int out_height,
    int out_width,
    int64_t total_rows) {

    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 8;
    constexpr int K_TOTAL = 144;

    __shared__ __align__(32) float a_hi[TILE_M * TILE_K];
    __shared__ __align__(32) float a_lo[TILE_M * TILE_K];
    __shared__ __align__(32) float b_hi[TILE_K * TILE_N];
    __shared__ __align__(32) float b_lo[TILE_K * TILE_N];
    __shared__ __align__(32) float result_tile[TILE_M * TILE_N];
    __shared__ int64_t row_base[TILE_M];

    const int tid = threadIdx.x;
    const int64_t output_spatial = static_cast<int64_t>(out_height) * out_width;
    const int64_t input_batch_stride = static_cast<int64_t>(16) * height * width;

    if (tid < TILE_M) {
        const int64_t row = static_cast<int64_t>(blockIdx.x) * TILE_M + tid;
        if (row < total_rows) {
            const int64_t batch_idx = row / output_spatial;
            const int64_t spatial_idx = row - batch_idx * output_spatial;
            const int out_y = static_cast<int>(spatial_idx / out_width);
            const int out_x = static_cast<int>(spatial_idx - static_cast<int64_t>(out_y) * out_width);
            row_base[tid] = batch_idx * input_batch_stride
                          + static_cast<int64_t>(out_y) * width + out_x;
        } else {
            row_base[tid] = -1;
        }
    }
    __syncthreads();

    using AFrag = wmma::fragment<
        wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using BFrag = wmma::fragment<
        wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using AccFrag = wmma::fragment<
        wmma::accumulator, 16, 16, 8, float>;

    AccFrag acc_hh, acc_lh, acc_hl;
    wmma::fill_fragment(acc_hh, 0.0f);
    wmma::fill_fragment(acc_lh, 0.0f);
    wmma::fill_fragment(acc_hl, 0.0f);

    const int warp = tid >> 5;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;

    for (int k_base = 0; k_base < K_TOTAL; k_base += TILE_K) {
        // Load the input patches directly into the implicit-GEMM tile.
        const int m = tid >> 3;
        const int kk = tid & 7;
        const int kg = k_base + kk;
        const int64_t base = row_base[m];

        float av = 0.0f;
        if (base >= 0) {
            const int ic = kg / 9;
            const int rem = kg - ic * 9;
            const int ky = rem / 3;
            const int kx = rem - ky * 3;
            av = input[base + static_cast<int64_t>(ic) * height * width
                            + static_cast<int64_t>(ky) * width + kx];
        }
        a_hi[m * TILE_K + kk] = tf32_round(av);
        a_lo[m * TILE_K + kk] = tf32_round(av - a_hi[m * TILE_K + kk]);

        // Load weights as a row-major [K, N] tile.
        const int bk = tid >> 6;
        const int bn = tid & 63;
        const int bkg = k_base + bk;
        const float bv = weight[static_cast<int64_t>(bn) * K_TOTAL + bkg];
        b_hi[bk * TILE_N + bn] = tf32_round(bv);
        b_lo[bk * TILE_N + bn] = tf32_round(bv - b_hi[bk * TILE_N + bn]);

        __syncthreads();

        AFrag a_frag_hi, a_frag_lo;
        BFrag b_frag_hi, b_frag_lo;
        wmma::load_matrix_sync(a_frag_hi, a_hi + warp_m * 16 * TILE_K, TILE_K);
        wmma::load_matrix_sync(a_frag_lo, a_lo + warp_m * 16 * TILE_K, TILE_K);
        wmma::load_matrix_sync(b_frag_hi, b_hi + warp_n * 16, TILE_N);
        wmma::load_matrix_sync(b_frag_lo, b_lo + warp_n * 16, TILE_N);

        // TF32x3: retain the high-high and both high-low cross terms.
        wmma::mma_sync(acc_hh, a_frag_hi, b_frag_hi, acc_hh);
        wmma::mma_sync(acc_lh, a_frag_lo, b_frag_hi, acc_lh);
        wmma::mma_sync(acc_hl, a_frag_hi, b_frag_lo, acc_hl);

        __syncthreads();
    }

    for (int i = 0; i < acc_hh.num_elements; ++i) {
        acc_hh.x[i] += acc_lh.x[i] + acc_hl.x[i];
    }

    wmma::store_matrix_sync(
        result_tile + warp_m * 16 * TILE_N + warp_n * 16,
        acc_hh,
        TILE_N,
        wmma::mem_row_major);

    __syncthreads();

    // Each warp reduces 16 rows, with lanes covering the 64 output channels.
    const int lane = tid & 31;
    for (int row_in_tile = warp; row_in_tile < TILE_M; row_in_tile += 16) {
        const int64_t row = static_cast<int64_t>(blockIdx.x) * TILE_M + row_in_tile;
        if (row < total_rows) {
            float local_min = FLT_MAX;
            for (int c = lane; c < TILE_N; c += 32) {
                const float value = result_tile[row_in_tile * TILE_N + c] + bias[c];
                local_min = fminf(local_min, value);
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                local_min = fminf(
                    local_min,
                    __shfl_down_sync(0xffffffff, local_min, offset));
            }

            if (lane == 0) {
                output[row] = tanhf(tanhf(local_min));
            }
        }
    }
}

torch::Tensor implicit_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "unexpected input dimensions");
    TORCH_CHECK(input.size(1) == 16 &&
                weight.size(0) == 64 &&
                weight.size(1) == 16 &&
                weight.size(2) == 3 &&
                weight.size(3) == 3 &&
                bias.size(0) == 64,
                "this kernel expects a 16-to-64 channel 3x3 convolution");

    const c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    TORCH_CHECK(out_height > 0 && out_width > 0, "input is too small");

    const int64_t total_rows =
        static_cast<int64_t>(batch) * out_height * out_width;
    auto output = torch::empty(
        {batch, 1, out_height, out_width}, input.options());

    constexpr int threads = 512;
    const int blocks = static_cast<int>((total_rows + 63) / 64);
    implicit_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        height,
        width,
        out_height,
        out_width,
        total_rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_implicit_conv = load_inline(
    name="implicit_conv_min_tanh_tf32x3",
    cpp_sources=_implicit_conv_cpp,
    cuda_sources=_implicit_conv_cuda,
    functions=["implicit_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _implicit_conv.implicit_conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
