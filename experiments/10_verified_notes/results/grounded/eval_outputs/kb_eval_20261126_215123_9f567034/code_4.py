import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

using namespace nvcuda;

__device__ __forceinline__ float round_to_tf32(float x) {
    float result;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

__global__ void implicit_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int KH, int KW, int OH, int OW,
    int Ktotal) {

    constexpr int TILE_M = 128;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 8;

    // The shared matrices hold TF32 high and residual-low parts.
    __shared__ float a_hi[TILE_M * TILE_K];
    __shared__ float a_lo[TILE_M * TILE_K];
    __shared__ float b_hi[TILE_N * TILE_K];
    __shared__ float b_lo[TILE_N * TILE_K];
    __shared__ float conv_tile[TILE_M * TILE_N];

    const int batch = blockIdx.y;
    const int spatial_base = blockIdx.x * TILE_M;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int spatial_count = OH * OW;
    const int k_blocks = (Ktotal + TILE_K - 1) / TILE_K;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wmma::fill_fragment(acc[i], 0.0f);
    }

    for (int kb = 0; kb < k_blocks; ++kb) {
        // Store A as row-major [spatial, K]. Threads vary over spatial
        // positions first to make the input gathers coalesced.
        for (int i = tid; i < TILE_M * TILE_K; i += blockDim.x) {
            const int m = i % TILE_M;
            const int kk = i / TILE_M;
            const int spatial = spatial_base + m;
            const int k = kb * TILE_K + kk;
            float value = 0.0f;

            if (spatial < spatial_count && k < Ktotal) {
                const int oy = spatial / OW;
                const int ox = spatial - oy * OW;
                const int c = k / (KH * KW);
                const int rem = k - c * (KH * KW);
                const int ky = rem / KW;
                const int kx = rem - ky * KW;
                const int64_t input_offset =
                    (((int64_t)batch * C + c) * H + oy + ky) * W + ox + kx;
                value = x[input_offset];
            }

            const float hi = round_to_tf32(value);
            a_hi[m * TILE_K + kk] = hi;
            a_lo[m * TILE_K + kk] = round_to_tf32(value - hi);
        }

        // Weights are stored as [output_channel, K], so vary over K first
        // for coalesced loads.
        for (int i = tid; i < TILE_N * TILE_K; i += blockDim.x) {
            const int kk = i % TILE_K;
            const int oc = i / TILE_K;
            const int k = kb * TILE_K + kk;
            float value = 0.0f;

            if (k < Ktotal) {
                value = weight[(int64_t)oc * Ktotal + k];
            }

            const float hi = round_to_tf32(value);
            b_hi[oc * TILE_K + kk] = hi;
            b_lo[oc * TILE_K + kk] = round_to_tf32(value - hi);
        }

        __syncthreads();

        const int m_tile = warp * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_hi_frag;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_lo_frag;

        wmma::load_matrix_sync(a_hi_frag, a_hi + m_tile * TILE_K, TILE_K);
        wmma::load_matrix_sync(a_lo_frag, a_lo + m_tile * TILE_K, TILE_K);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::col_major> b_hi_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::col_major> b_lo_frag;

            const float* b_hi_ptr = b_hi + nt * 16 * TILE_K;
            const float* b_lo_ptr = b_lo + nt * 16 * TILE_K;
            wmma::load_matrix_sync(b_hi_frag, b_hi_ptr, TILE_K);
            wmma::load_matrix_sync(b_lo_frag, b_lo_ptr, TILE_K);

            // Three-product TF32 decomposition: high*high, high*low,
            // and low*high. The low*low term is omitted.
            wmma::mma_sync(acc[nt], a_hi_frag, b_hi_frag, acc[nt]);
            wmma::mma_sync(acc[nt], a_hi_frag, b_lo_frag, acc[nt]);
            wmma::mma_sync(acc[nt], a_lo_frag, b_hi_frag, acc[nt]);
        }

        __syncthreads();
    }

    const int m_tile = warp * 16;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        float* dst = conv_tile + m_tile * TILE_N + nt * 16;
        wmma::store_matrix_sync(dst, acc[nt], TILE_N, wmma::mem_row_major);
    }

    __syncthreads();

    // Reduce channels, add the convolution bias, and fuse both tanh calls.
    for (int m = tid; m < TILE_M; m += blockDim.x) {
        const int spatial = spatial_base + m;
        if (spatial < spatial_count) {
            float minimum = conv_tile[m * TILE_N] + bias[0];
            #pragma unroll
            for (int c = 1; c < TILE_N; ++c) {
                const float value = conv_tile[m * TILE_N + c] + bias[c];
                minimum = fminf(minimum, value);
            }
            output[(int64_t)batch * spatial_count + spatial] =
                tanhf(tanhf(minimum));
        }
    }
}

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(weight.size(0) == 64,
                "this fused kernel expects 64 output channels");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int N = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int KH = static_cast<int>(weight.size(2));
    const int KW = static_cast<int>(weight.size(3));
    const int OH = H - KH + 1;
    const int OW = W - KW + 1;
    const int Ktotal = C * KH * KW;

    TORCH_CHECK(OH > 0 && OW > 0, "kernel must fit inside the input");

    auto output = torch::empty({N, 1, OH, OW}, x.options());
    constexpr int TILE_M = 128;
    const dim3 grid((OH * OW + TILE_M - 1) / TILE_M, N);
    const dim3 block(256);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    implicit_conv_min_tanh_kernel<<<grid, block, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, KH, KW, OH, OW, Ktotal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_conv_extension = load_inline(
    name="implicit_conv_min_tanh_ext",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _conv_extension.conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
