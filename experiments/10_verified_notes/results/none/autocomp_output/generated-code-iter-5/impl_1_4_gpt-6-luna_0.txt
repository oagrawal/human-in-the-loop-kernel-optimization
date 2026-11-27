import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_fused_conv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

namespace wmma = nvcuda::wmma;

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int height,
    int width,
    int out_height,
    int out_width) {

    // Each CTA computes a 64-position x 64-channel output tile.
    constexpr int M_TILES = 4;
    constexpr int N_TILES = 4;
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 16;
    constexpr int TILE_K = 8;
    constexpr int INPUT_CHANNELS = 16;
    constexpr int OUTPUT_CHANNELS = 64;
    constexpr int K_SIZE = INPUT_CHANNELS * 3 * 3;
    constexpr int POSITIONS_PER_CTA = M_TILES * TILE_M;

    __shared__ __align__(32) float a_shared[M_TILES][TILE_M][TILE_K];
    __shared__ __align__(32) float b_shared[N_TILES][TILE_K][TILE_N];
    __shared__ __align__(32) float accum_shared[M_TILES][N_TILES][TILE_M][TILE_N];

    const int tid = threadIdx.x;
    const int batch = blockIdx.y;
    const int first_position = blockIdx.x * POSITIONS_PER_CTA;

    const int warp = tid >> 5;
    const int m_tile = warp >> 2;
    const int n_tile = warp & 3;

    wmma::fragment<wmma::matrix_a, 16, 16, 8, float, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8, float, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    for (int k_base = 0; k_base < K_SIZE; k_base += TILE_K) {
        // Materialize one small implicit-GEMM tile of input patches.
        if (tid < M_TILES * TILE_M * TILE_K) {
            const int idx = tid;
            const int mt = idx / (TILE_M * TILE_K);
            const int rem = idx - mt * TILE_M * TILE_K;
            const int mi = rem / TILE_K;
            const int ki = rem - mi * TILE_K;

            const int position = first_position + mt * TILE_M + mi;
            const int k = k_base + ki;

            float value = 0.0f;
            if (position < out_height * out_width) {
                const int ic = k / 9;
                const int kernel_pos = k - ic * 9;
                const int kh = kernel_pos / 3;
                const int kw = kernel_pos - kh * 3;
                const int oy = position / out_width;
                const int ox = position - oy * out_width;

                const int64_t input_offset =
                    ((static_cast<int64_t>(batch) * INPUT_CHANNELS + ic) * height
                     + oy + kh) * width + ox + kw;
                value = x[input_offset];
            }
            a_shared[mt][mi][ki] = value;
        }

        // Load the corresponding weight tiles, arranged as [K, output_channel].
        if (tid < N_TILES * TILE_K * TILE_N) {
            const int idx = tid;
            const int nt = idx / (TILE_K * TILE_N);
            const int rem = idx - nt * TILE_K * TILE_N;
            const int ki = rem / TILE_N;
            const int ni = rem - ki * TILE_N;

            const int k = k_base + ki;
            const int oc = nt * TILE_N + ni;
            b_shared[nt][ki][ni] = weight[oc * K_SIZE + k];
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, &a_shared[m_tile][0][0], TILE_K);
        wmma::load_matrix_sync(b_frag, &b_shared[n_tile][0][0], TILE_N);

        // WMMA TF32 fragments require explicit conversion of the inputs.
        #pragma unroll
        for (int i = 0; i < a_frag.num_elements; ++i) {
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
        }
        #pragma unroll
        for (int i = 0; i < b_frag.num_elements; ++i) {
            b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
        }

        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag, wmma::precision::tf32);
        __syncthreads();
    }

    wmma::store_matrix_sync(
        &accum_shared[m_tile][n_tile][0][0],
        acc_frag,
        TILE_N,
        wmma::mem_row_major);
    __syncthreads();

    // Reduce the 64 biased channels and apply the two tanh operations.
    if (tid < POSITIONS_PER_CTA) {
        const int position = first_position + tid;
        if (position < out_height * out_width) {
            const int mt = tid / TILE_M;
            const int mi = tid - mt * TILE_M;

            float min_value = CUDART_INF_F;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                #pragma unroll
                for (int ni = 0; ni < TILE_N; ++ni) {
                    const int oc = nt * TILE_N + ni;
                    const float value =
                        accum_shared[mt][nt][mi][ni] + bias[oc];
                    min_value = value < min_value ? value : min_value;
                }
            }

            const int64_t output_offset =
                static_cast<int64_t>(batch) * out_height * out_width + position;
            out[output_offset] = tanhf(tanhf(min_value));
        }
    }
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "unexpected input dimensions");
    TORCH_CHECK(x.size(1) == 16 && weight.size(0) == 64 &&
                weight.size(1) == 16 && weight.size(2) == 3 &&
                weight.size(3) == 3 && bias.size(0) == 64,
                "expected a 16-input-channel, 64-output-channel 3x3 convolution");

    const c10::cuda::CUDAGuard device_guard(x.device());

    const int batch_size = static_cast<int>(x.size(0));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    TORCH_CHECK(out_height > 0 && out_width > 0, "input is too small");

    auto out = torch::empty(
        {batch_size, 1, out_height, out_width}, x.options());

    constexpr int threads = 512;
    const int positions = out_height * out_width;
    const int blocks_x = (positions + 64 - 1) / 64;

    fused_conv_min_tanh_kernel<<<
        dim3(blocks_x, batch_size),
        threads,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            batch_size,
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
