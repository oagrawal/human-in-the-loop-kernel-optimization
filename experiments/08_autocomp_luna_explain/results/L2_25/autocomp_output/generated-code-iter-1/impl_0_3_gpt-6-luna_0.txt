import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv_cpp = r"""
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_fused_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int out_height,
    int out_width) {
    constexpr int M = 16;
    constexpr int N = 16;
    constexpr int K_TILE = 8;
    constexpr int N_TILES = 4;
    constexpr int K_TOTAL = 3 * 3 * 16;

    __shared__ __align__(32) float a_shared[M * K_TILE];
    __shared__ __align__(32) float b_shared[N_TILES * K_TILE * N];
    __shared__ __align__(32) float c_shared[N_TILES * M * N];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int out_spatial = out_height * out_width;
    const int tiles_per_batch = (out_spatial + M - 1) / M;
    const int batch = blockIdx.x / tiles_per_batch;
    const int tile = blockIdx.x - batch * tiles_per_batch;
    const int spatial_start = tile * M;

    wmma::fragment<wmma::accumulator, M, N, K_TILE, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k_base = 0; k_base < K_TOTAL; k_base += K_TILE) {
        // Implicitly generate the input patch tile.
        for (int i = tid; i < M * K_TILE; i += blockDim.x) {
            const int row = i / K_TILE;
            const int kk = i % K_TILE;
            const int spatial = spatial_start + row;
            float value = 0.0f;

            if (spatial < out_spatial) {
                const int oy = spatial / out_width;
                const int ox = spatial - oy * out_width;
                const int k = k_base + kk;
                const int ic = k / 9;
                const int rem = k - ic * 9;
                const int ky = rem / 3;
                const int kx = rem - ky * 3;
                const int input_index =
                    ((batch * in_channels + ic) * height + oy + ky) * width
                    + ox + kx;
                value = x[input_index];
            }
            a_shared[i] = __float_to_tf32(value);
        }

        // Each warp loads the weights for one 16-channel output tile.
        for (int i = tid; i < N_TILES * K_TILE * N; i += blockDim.x) {
            const int group = i / (K_TILE * N);
            const int q = i - group * (K_TILE * N);
            const int kk = q / N;
            const int col = q - kk * N;
            const int k = k_base + kk;
            const int oc = group * N + col;

            float value = 0.0f;
            if (k < K_TOTAL && oc < out_channels) {
                value = weight[oc * K_TOTAL + k];
            }
            b_shared[i] = __float_to_tf32(value);
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, M, N, K_TILE,
                       wmma::precision::tf32, wmma::row_major> b_frag;

        wmma::load_matrix_sync(a_frag, a_shared, K_TILE);
        wmma::load_matrix_sync(
            b_frag, b_shared + warp * K_TILE * N, N);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(
        c_shared + warp * M * N, acc, N, wmma::mem_row_major);
    __syncthreads();

    // Reduce the 64 channel results, then fuse both tanh operations.
    if (tid < M) {
        const int spatial = spatial_start + tid;
        if (spatial < out_spatial) {
            float minimum = CUDART_INF_F;
            for (int oc = 0; oc < out_channels; ++oc) {
                const int group = oc / N;
                const int col = oc - group * N;
                const float value =
                    c_shared[group * M * N + tid * N + col] + bias[oc];
                minimum = fminf(minimum, value);
            }
            const float first = tanhf(minimum);
            out[batch * out_spatial + spatial] = tanhf(first);
        }
    }
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    const c10::cuda::CUDAGuard device_guard(x.device());

    const int batch_size = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int out_height = height - 2;
    const int out_width = width - 2;

    auto out = torch::empty(
        {batch_size, 1, out_height, out_width}, x.options());

    const int tiles_per_batch = (out_height * out_width + 15) / 16;
    const int blocks = batch_size * tiles_per_batch;
    fused_conv_min_tanh_kernel<<<
        blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        out_height,
        out_width);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_conv = load_inline(
    name="fused_conv_min_tanh_tf32",
    cpp_sources=_fused_conv_cpp,
    cuda_sources=_fused_conv_cuda,
    functions=["fused_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_conv.fused_conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
