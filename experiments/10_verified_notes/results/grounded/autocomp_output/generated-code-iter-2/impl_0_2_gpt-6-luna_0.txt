import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor implicit_conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride,
    int64_t padding,
    int64_t dilation);

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

template <int CIN, int KH, int KW>
__global__ void implicit_conv_tf32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int64_t batch,
    int64_t height,
    int64_t width,
    int64_t out_height,
    int64_t out_width,
    int out_channels,
    int stride,
    int padding,
    int dilation) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 8;
    constexpr int K = CIN * KH * KW;
    constexpr int REDUCTION_SPATIAL = KH * KW;
    constexpr int WARPS_M = BM / 16;
    constexpr int WARPS_N = BN / 16;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int64_t out_spatial = out_height * out_width;
    const int64_t total_m = batch * out_spatial;
    const int64_t tile_m = static_cast<int64_t>(blockIdx.x) * BM;
    const int64_t tile_n = static_cast<int64_t>(blockIdx.y) * BN;

    __shared__ __align__(32) float sA_hi[BM * BK];
    __shared__ __align__(32) float sA_lo[BM * BK];
    __shared__ __align__(32) float sB_hi[BK * BN];
    __shared__ __align__(32) float sB_lo[BK * BN];
    __shared__ __align__(32) float sC[BM * BN];

    const int a_row = tid / BK;
    const int a_k_offset = tid % BK;
    const int64_t m = tile_m + a_row;
    const bool valid_m = m < total_m;
    const int64_t pos = valid_m ? (m % out_spatial) : 0;
    const int64_t batch_idx = valid_m ? (m / out_spatial) : 0;
    const int64_t out_y = pos / out_width;
    const int64_t out_x = pos % out_width;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k_base = 0; k_base < K; k_base += BK) {
        const int a_k = k_base + a_k_offset;
        float a_value = 0.0f;

        if (valid_m && a_k < K) {
            const int in_c = a_k / REDUCTION_SPATIAL;
            const int rem = a_k - in_c * REDUCTION_SPATIAL;
            const int ky = rem / KW;
            const int kx = rem - ky * KW;
            const int64_t in_y = out_y * stride - padding + ky * dilation;
            const int64_t in_x = out_x * stride - padding + kx * dilation;

            if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
                const int64_t x_index =
                    ((batch_idx * CIN + in_c) * height + in_y) * width + in_x;
                a_value = x[x_index];
            }
        }

        const float a_hi = __float_to_tf32(a_value);
        sA_hi[tid] = a_hi;
        sA_lo[tid] = a_value - a_hi;

        for (int j = 0; j < 2; ++j) {
            const int b_idx = tid + j * 256;
            const int b_k_offset = b_idx / BN;
            const int b_n_offset = b_idx % BN;
            const int b_k = k_base + b_k_offset;
            const int64_t n = tile_n + b_n_offset;

            float b_value = 0.0f;
            if (b_k < K && n < out_channels) {
                b_value = weight[n * K + b_k];
            }

            const float b_hi = __float_to_tf32(b_value);
            sB_hi[b_idx] = b_hi;
            sB_lo[b_idx] = b_value - b_hi;
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_hi_frag;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_lo_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_hi_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_lo_frag;

        const int a_offset = warp_m * 16 * BK;
        const int b_offset = warp_n * 16;
        wmma::load_matrix_sync(a_hi_frag, sA_hi + a_offset, BK);
        wmma::load_matrix_sync(a_lo_frag, sA_lo + a_offset, BK);
        wmma::load_matrix_sync(b_hi_frag, sB_hi + b_offset, BN);
        wmma::load_matrix_sync(b_lo_frag, sB_lo + b_offset, BN);

        // Three-product TF32 decomposition: high*high, high*low, low*high.
        wmma::mma_sync(acc, a_hi_frag, b_hi_frag, acc);
        wmma::mma_sync(acc, a_hi_frag, b_lo_frag, acc);
        wmma::mma_sync(acc, a_lo_frag, b_hi_frag, acc);

        // Ensure all warps have finished reading shared tiles before reuse.
        __syncthreads();
    }

    const int c_offset = warp_m * 16 * BN + warp_n * 16;
    wmma::store_matrix_sync(sC + c_offset, acc, BN, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += blockDim.x) {
        const int row = idx / BN;
        const int col = idx % BN;
        const int64_t out_m = tile_m + row;
        const int64_t out_n = tile_n + col;

        if (out_m < total_m && out_n < out_channels) {
            const int64_t out_pos = out_m % out_spatial;
            const int64_t out_batch = out_m / out_spatial;
            const int64_t out_index =
                (out_batch * out_channels + out_n) * out_spatial + out_pos;
            out[out_index] = sC[idx];
        }
    }
}

torch::Tensor implicit_conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride,
    int64_t padding,
    int64_t dilation) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.size(1) == 16 && weight.size(1) == 16 &&
                weight.size(2) == 3 && weight.size(3) == 3,
                "this implicit-GEMM kernel expects 16 input channels and a 3x3 kernel");
    TORCH_CHECK(stride > 0 && dilation > 0, "stride and dilation must be positive");

    const int64_t batch = x.size(0);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int out_channels = static_cast<int>(weight.size(0));
    const int64_t out_height =
        (height + 2 * padding - dilation * 2 - 1) / stride + 1;
    const int64_t out_width =
        (width + 2 * padding - dilation * 2 - 1) / stride + 1;

    auto out = torch::empty(
        {batch, out_channels, out_height, out_width}, x.options());

    constexpr int BM = 32;
    constexpr int BN = 64;
    const int64_t total_m = batch * out_height * out_width;
    const dim3 grid(
        static_cast<unsigned int>((total_m + BM - 1) / BM),
        static_cast<unsigned int>((out_channels + BN - 1) / BN));

    implicit_conv_tf32_kernel<16, 3, 3>
        <<<grid, 256, 0,
           at::cuda::getCurrentCUDAStream(x.get_device()).stream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            out.data_ptr<float>(),
            batch,
            height,
            width,
            out_height,
            out_width,
            out_channels,
            static_cast<int>(stride),
            static_cast<int>(padding),
            static_cast<int>(dilation));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t batch = idx / spatial;
    const int64_t pos = idx - batch * spatial;
    const int64_t base = batch * channels * spatial + pos;

    float minimum = raw[base] + bias[0];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value = raw[base + static_cast<int64_t>(c) * spatial] + bias[c];
        minimum = fminf(minimum, value);
    }

    out[idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t total = batch * spatial;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            spatial,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_custom_ops = load_inline(
    name="implicit_tf32_conv_fused_postprocess",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["implicit_conv_cuda", "fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _custom_ops.implicit_conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0],
        )
        return _custom_ops.fused_postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
