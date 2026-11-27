import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor implicit_conv_cuda(torch::Tensor x, torch::Tensor weight);
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

using namespace nvcuda;

__global__ void implicit_conv_tf32x3_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ conv,
    int64_t batch_size,
    int64_t in_channels,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    int64_t spatial,
    int64_t reduction_size,
    int kernel_h,
    int kernel_w) {

    constexpr int M = 64;
    constexpr int N = 64;
    constexpr int K_TILE = 8;

    __shared__ float a_hi[M * K_TILE];
    __shared__ float a_lo[M * K_TILE];
    __shared__ float b_hi[K_TILE * N];
    __shared__ float b_lo[K_TILE * N];
    __shared__ float accum_tile[M * 72];

    const int batch = static_cast<int>(blockIdx.y);
    const int m_base = static_cast<int>(blockIdx.x) * M;
    const int warp = threadIdx.x >> 5;
    const int m_warp = warp >> 1;
    const int n_pair = (warp & 1) * 2;

    using AFrag = wmma::fragment<
        wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using BFrag = wmma::fragment<
        wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using CFrag = wmma::fragment<
        wmma::accumulator, 16, 16, 8, float>;

    CFrag c0, c1;
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    const int64_t in_plane = in_h * in_w;
    const int64_t kernel_area = static_cast<int64_t>(kernel_h) * kernel_w;
    const int64_t k_tiles = (reduction_size + K_TILE - 1) / K_TILE;

    for (int64_t kt = 0; kt < k_tiles; ++kt) {
        for (int idx = threadIdx.x; idx < M * K_TILE; idx += blockDim.x) {
            const int row = idx / K_TILE;
            const int kk = idx % K_TILE;
            const int64_t q = static_cast<int64_t>(m_base) + row;
            const int64_t k = kt * K_TILE + kk;
            float v = 0.0f;

            if (q < spatial && k < reduction_size) {
                const int ic = static_cast<int>(k / kernel_area);
                const int rem = static_cast<int>(k % kernel_area);
                const int kh = rem / kernel_w;
                const int kw = rem % kernel_w;
                const int64_t ih = q / out_w + kh;
                const int64_t iw = q % out_w + kw;
                const int64_t offset =
                    (static_cast<int64_t>(batch) * in_channels + ic) * in_plane
                    + ih * in_w + iw;
                v = x[offset];
            }

            const float hi = __float_to_tf32(v);
            a_hi[idx] = hi;
            a_lo[idx] = __float_to_tf32(v - hi);
        }

        for (int idx = threadIdx.x; idx < K_TILE * N; idx += blockDim.x) {
            const int kk = idx / N;
            const int oc = idx % N;
            const int64_t k = kt * K_TILE + kk;
            float v = 0.0f;

            if (k < reduction_size) {
                v = weight[static_cast<int64_t>(oc) * reduction_size + k];
            }

            const float hi = __float_to_tf32(v);
            b_hi[idx] = hi;
            b_lo[idx] = __float_to_tf32(v - hi);
        }
        __syncthreads();

        AFrag a_h, a_l;
        wmma::load_matrix_sync(a_h, a_hi + m_warp * 16 * K_TILE, K_TILE);
        wmma::load_matrix_sync(a_l, a_lo + m_warp * 16 * K_TILE, K_TILE);

        BFrag b_h, b_l;
        wmma::load_matrix_sync(b_h, b_hi + n_pair * 16, N);
        wmma::load_matrix_sync(b_l, b_lo + n_pair * 16, N);
        wmma::mma_sync(c0, a_h, b_h, c0);
        wmma::mma_sync(c0, a_l, b_h, c0);
        wmma::mma_sync(c0, a_h, b_l, c0);

        wmma::load_matrix_sync(b_h, b_hi + (n_pair + 1) * 16, N);
        wmma::load_matrix_sync(b_l, b_lo + (n_pair + 1) * 16, N);
        wmma::mma_sync(c1, a_h, b_h, c1);
        wmma::mma_sync(c1, a_l, b_h, c1);
        wmma::mma_sync(c1, a_h, b_l, c1);

        __syncthreads();
    }

    const int n0 = n_pair * 16;
    wmma::store_matrix_sync(
        accum_tile + m_warp * 16 * 72 + n0, c0, 72, wmma::mem_row_major);
    wmma::store_matrix_sync(
        accum_tile + m_warp * 16 * 72 + n0 + 16,
        c1,
        72,
        wmma::mem_row_major);
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * N; idx += blockDim.x) {
        const int oc = idx / M;
        const int row = idx % M;
        const int64_t q = static_cast<int64_t>(m_base) + row;
        if (q < spatial) {
            conv[(static_cast<int64_t>(batch) * N + oc) * spatial + q] =
                accum_tile[row * 72 + oc];
        }
    }
}

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t spatial_size,
    int channels) {

    const int64_t q =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= total_positions) {
        return;
    }

    const int64_t batch = q / spatial_size;
    const int64_t spatial = q - batch * spatial_size;
    const int64_t batch_offset =
        batch * static_cast<int64_t>(channels) * spatial_size;

    float min_value = conv[batch_offset + spatial] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            conv[batch_offset + static_cast<int64_t>(c) * spatial_size + spatial]
            + bias[c];
        min_value = value < min_value ? value : min_value;
    }

    out[q] = tanhf(tanhf(min_value));
}

torch::Tensor implicit_conv_cuda(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32,
                "weight must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weights");
    TORCH_CHECK(weight.size(0) == 64,
                "this kernel expects 64 output channels");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t batch = x.size(0);
    const int64_t in_channels = x.size(1);
    const int64_t in_h = x.size(2);
    const int64_t in_w = x.size(3);
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int64_t out_h = in_h - kernel_h + 1;
    const int64_t out_w = in_w - kernel_w + 1;
    const int64_t spatial = out_h * out_w;
    const int64_t reduction_size =
        in_channels * static_cast<int64_t>(kernel_h) * kernel_w;

    auto conv = torch::empty({batch, 64, out_h, out_w}, x.options());

    const dim3 block(256);
    const dim3 grid((spatial + 63) / 64, batch);
    implicit_conv_tf32x3_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        conv.data_ptr<float>(),
        batch,
        in_channels,
        in_h,
        in_w,
        out_h,
        out_w,
        spatial,
        reduction_size,
        kernel_h,
        kernel_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return conv;
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto out = torch::empty({batch, 1, height, width}, conv.options());
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    fused_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        spatial_size,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="implicit_tf32x3_conv_and_min_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["implicit_conv_cuda", "fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = _fused_ops.implicit_conv_cuda(x, self.conv.weight)
        return _fused_ops.fused_min_tanh_cuda(conv, self.conv.bias)
