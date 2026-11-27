import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh_cuda(torch::Tensor x,
                                 torch::Tensor weight,
                                 torch::Tensor bias);

torch::Tensor conv_min_tanh(torch::Tensor x,
                            torch::Tensor weight,
                            torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "Inputs must be FP32 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "Inputs must be contiguous");
    return conv_min_tanh_cuda(x, weight, bias);
}
"""


_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

using namespace nvcuda;

__global__ void implicit_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int in_channels,
    int height,
    int width,
    int kernel_size,
    int out_height,
    int out_width) {

    constexpr int TILE_M = 32;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 8;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int m_tile = warp_id >> 2;
    const int n_tile = warp_id & 3;

    const int total_positions = batch * out_height * out_width;
    const int position_base = blockIdx.x * TILE_M;
    const int k_total = in_channels * kernel_size * kernel_size;

    __shared__ __align__(32) float shA[TILE_M * TILE_K];
    __shared__ __align__(32) float shB[TILE_K * TILE_N];
    __shared__ __align__(32) float shC[TILE_M * TILE_N];

    wmma::fragment<wmma::matrix_a, 16, 8, 8,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 8, 8,
                   wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 8, 8, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < k_total; k_base += TILE_K) {
        // Gather an implicit-im2col tile from NCHW input.
        const int a_idx = tid;
        if (a_idx < TILE_M * TILE_K) {
            const int m = a_idx / TILE_K;
            const int kk = a_idx % TILE_K;
            const int p = position_base + m;
            const int k = k_base + kk;
            float value = 0.0f;

            if (p < total_positions && k < k_total) {
                const int spatial = p % (out_height * out_width);
                const int b = p / (out_height * out_width);
                const int oh = spatial / out_width;
                const int ow = spatial % out_width;

                const int kernel_area = kernel_size * kernel_size;
                const int ic = k / kernel_area;
                const int kernel_offset = k % kernel_area;
                const int ky = kernel_offset / kernel_size;
                const int kx = kernel_offset % kernel_size;

                const int input_offset =
                    ((b * in_channels + ic) * height + (oh + ky)) * width
                    + (ow + kx);
                value = x[input_offset];
            }
            shA[a_idx] = value;
        }

        // Stage the corresponding [K, output-channel] weight tile.
        for (int b_idx = tid; b_idx < TILE_K * TILE_N; b_idx += blockDim.x) {
            const int kk = b_idx / TILE_N;
            const int oc = b_idx % TILE_N;
            const int k = k_base + kk;
            shB[b_idx] = (k < k_total)
                ? weight[oc * k_total + k]
                : 0.0f;
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, shA + m_tile * 16 * TILE_K, TILE_K);
        wmma::load_matrix_sync(b_frag, shB + n_tile * 8, TILE_N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag,
                       wmma::precision::tf32);
        __syncthreads();
    }

    // Each warp stores one 16x8 output-channel fragment.
    wmma::store_matrix_sync(
        shC + m_tile * 16 * TILE_N + n_tile * 8,
        acc_frag, TILE_N, wmma::mem_row_major);
    __syncthreads();

    // Reduce the 64 biased channel values and apply tanh twice.
    if (tid < TILE_M) {
        const int p = position_base + tid;
        if (p < total_positions) {
            float minimum = shC[tid * TILE_N] + bias[0];
            for (int c = 1; c < TILE_N; ++c) {
                const float value = shC[tid * TILE_N + c] + bias[c];
                if (value < minimum) {
                    minimum = value;
                }
            }
            out[p] = tanhf(tanhf(minimum));
        }
    }
}

torch::Tensor conv_min_tanh_cuda(torch::Tensor x,
                                 torch::Tensor weight,
                                 torch::Tensor bias) {
    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int kernel_size = static_cast<int>(weight.size(2));
    const int out_channels = static_cast<int>(weight.size(0));

    TORCH_CHECK(out_channels == 64,
                "This fused kernel expects 64 output channels");
    TORCH_CHECK(weight.size(3) == kernel_size,
                "This fused kernel expects a square convolution kernel");

    const int out_height = height - kernel_size + 1;
    const int out_width = width - kernel_size + 1;
    auto out = torch::empty({batch, 1, out_height, out_width}, x.options());

    const int total_positions = batch * out_height * out_width;
    const int blocks = (total_positions + 31) / 32;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    implicit_conv_min_tanh_kernel<<<blocks, 256, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch,
        in_channels,
        height,
        width,
        kernel_size,
        out_height,
        out_width);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_fused_conv = load_inline(
    name="fused_implicit_conv_min_tanh_tf32",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Fused valid convolution, channel-wise minimum, and two tanh operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused_op = _fused_conv

    def forward(self, x):
        return self.fused_op.conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
