import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cuda_cpp = r"""
torch::Tensor implicit_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""


_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>

using namespace nvcuda;

__global__ void implicit_conv2d_tf32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch,
    int cin,
    int hin,
    int win,
    int cout,
    int kh_size,
    int kw_size,
    int hout,
    int wout,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w)
{
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int TILE_K = 8;
    constexpr int WARPS = 4;
    constexpr int POSITIONS_PER_BLOCK = TILE_N * WARPS;

    __shared__ __align__(32) float tile_a[TILE_M * TILE_K];
    __shared__ __align__(32) float tile_b[WARPS * TILE_K * TILE_N];
    __shared__ __align__(32) float tile_c[WARPS * TILE_M * TILE_N];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int channel_base = blockIdx.x * TILE_M;
    const int position_base = blockIdx.y * POSITIONS_PER_BLOCK;
    const int spatial_size = hout * wout;
    const int reduction_size = cin * kh_size * kw_size;

    wmma::fragment<wmma::matrix_a, TILE_M, TILE_N, TILE_K,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_M, TILE_N, TILE_K,
                   wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_M, TILE_N, TILE_K, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < reduction_size; k_base += TILE_K) {
        // Load a 16 x 8 weight tile.
        for (int i = threadIdx.x; i < TILE_M * TILE_K; i += blockDim.x) {
            const int m = i / TILE_K;
            const int kk = i - m * TILE_K;
            const int oc = channel_base + m;
            const int k = k_base + kk;
            float v = 0.0f;
            if (oc < cout && k < reduction_size) {
                v = weight[static_cast<int64_t>(oc) * reduction_size + k];
            }
            tile_a[i] = v;
        }

        // Gather four 8 x 16 input tiles for four neighboring position tiles.
        for (int i = threadIdx.x; i < WARPS * TILE_K * TILE_N; i += blockDim.x) {
            const int warp_idx = i / (TILE_K * TILE_N);
            const int rem = i - warp_idx * TILE_K * TILE_N;
            const int kk = rem / TILE_N;
            const int col = rem - kk * TILE_N;
            const int k = k_base + kk;
            const int pos = position_base + warp_idx * TILE_N + col;
            float v = 0.0f;

            if (k < reduction_size && pos < spatial_size) {
                const int ci = k / (kh_size * kw_size);
                const int kernel_pos = k - ci * kh_size * kw_size;
                const int kh = kernel_pos / kw_size;
                const int kw = kernel_pos - kh * kw_size;
                const int oh = pos / wout;
                const int ow = pos - oh * wout;
                const int ih = oh * stride_h - padding_h + kh * dilation_h;
                const int iw = ow * stride_w - padding_w + kw * dilation_w;

                if (ih >= 0 && ih < hin && iw >= 0 && iw < win) {
                    const int b = blockIdx.z;
                    const int64_t offset =
                        ((static_cast<int64_t>(b) * cin + ci) * hin + ih) * win + iw;
                    v = input[offset];
                }
            }
            tile_b[i] = v;
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, tile_a, TILE_K);
        wmma::load_matrix_sync(
            b_frag, tile_b + warp * TILE_K * TILE_N, TILE_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(
        tile_c + warp * TILE_M * TILE_N, acc_frag, TILE_N, wmma::mem_row_major);
    __syncthreads();

    for (int i = threadIdx.x; i < WARPS * TILE_M * TILE_N; i += blockDim.x) {
        const int warp_idx = i / (TILE_M * TILE_N);
        const int rem = i - warp_idx * TILE_M * TILE_N;
        const int m = rem / TILE_N;
        const int col = rem - m * TILE_N;
        const int oc = channel_base + m;
        const int pos = position_base + warp_idx * TILE_N + col;

        if (oc < cout && pos < spatial_size) {
            const int b = blockIdx.z;
            const int64_t offset =
                (static_cast<int64_t>(b) * cout + oc) * spatial_size + pos;
            output[offset] = tile_c[i];
        }
    }
}

torch::Tensor implicit_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t padding_h,
    int64_t padding_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int cin = static_cast<int>(input.size(1));
    const int hin = static_cast<int>(input.size(2));
    const int win = static_cast<int>(input.size(3));
    const int cout = static_cast<int>(weight.size(0));
    const int kh_size = static_cast<int>(weight.size(2));
    const int kw_size = static_cast<int>(weight.size(3));

    const int hout =
        (hin + 2 * static_cast<int>(padding_h) -
         static_cast<int>(dilation_h) * (kh_size - 1) - 1) /
            static_cast<int>(stride_h) +
        1;
    const int wout =
        (win + 2 * static_cast<int>(padding_w) -
         static_cast<int>(dilation_w) * (kw_size - 1) - 1) /
            static_cast<int>(stride_w) +
        1;

    auto output = torch::empty(
        {batch, cout, hout, wout}, input.options().dtype(torch::kFloat32));

    constexpr int threads = 128;
    const int positions_per_block = 16 * 4;
    const dim3 grid(
        (cout + 15) / 16,
        (hout * wout + positions_per_block - 1) / positions_per_block,
        batch);

    implicit_conv2d_tf32_kernel<<<
        grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        cin,
        hin,
        win,
        cout,
        kh_size,
        kw_size,
        hout,
        wout,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(padding_h),
        static_cast<int>(padding_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int64_t total_positions)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) return;

    const int64_t spatial_size = static_cast<int64_t>(height) * width;
    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base =
        batch_idx * channels * spatial_size + spatial_idx;

    float min_val = conv[base] + bias[0];
    bool has_nan = isnan(min_val);

    for (int c = 1; c < channels; ++c) {
        const float value =
            conv[base + static_cast<int64_t>(c) * spatial_size] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, value);
        }
    }

    if (has_nan) min_val = nanf("");
    const float first_tanh = tanhf(min_val);
    out[idx] = tanhf(first_tanh);
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias)
{
    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int64_t total_positions =
        static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty(
        {batch, 1, height, width}, conv.options());

    c10::cuda::CUDAGuard device_guard(conv.device());
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    fused_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_cuda_ops = load_inline(
    name="implicit_tf32_conv_fused_post",
    cpp_sources=_cuda_cpp,
    cuda_sources=_cuda_src,
    functions=["implicit_conv2d_cuda", "fused_min_tanh_cuda"],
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
        conv = _cuda_ops.implicit_conv2d_cuda(
            x,
            weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _cuda_ops.fused_min_tanh_cuda(conv, self.conv.bias)
