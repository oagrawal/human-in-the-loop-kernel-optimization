import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight);
torch::Tensor postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

using namespace nvcuda;

template <int CIN, int COUT, int KH, int KW>
__global__ void implicit_gemm_tf32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int height,
    int width,
    int out_height,
    int out_width,
    int64_t plane_size) {
    constexpr int TILE_M = 256;
    constexpr int TILE_N = 64;
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 8;
    constexpr int NUM_M_TILES = TILE_M / WMMA_M;
    constexpr int NUM_N_TILES = TILE_N / WMMA_N;
    constexpr int K_TOTAL = CIN * KH * KW;
    constexpr int K_STEPS = (K_TOTAL + WMMA_K - 1) / WMMA_K;

    const int batch = static_cast<int>(blockIdx.y);
    const int spatial_base = static_cast<int>(blockIdx.x) * TILE_M;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int n_tile = warp >> 1;
    const int m_group = warp & 1;

    __shared__ __align__(32) float shared_a[TILE_M][WMMA_K];
    __shared__ __align__(32) float shared_b[WMMA_K][TILE_N];
    __shared__ __align__(32) float shared_c[8][WMMA_M][WMMA_N];

    using namespace nvcuda::wmma;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> accum[8];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        fill_fragment(accum[i], 0.0f);
    }

    for (int k_base = 0; k_base < K_STEPS * WMMA_K; k_base += WMMA_K) {
        // Stage an implicit-GEMM activation tile, generating each patch element
        // directly from the NCHW input.
        for (int q = tid; q < TILE_M * WMMA_K; q += blockDim.x) {
            const int m = q % TILE_M;
            const int kk = q / TILE_M;
            const int k = k_base + kk;
            float value = 0.0f;

            const int spatial = spatial_base + m;
            if (k < K_TOTAL && spatial < plane_size) {
                const int ci = k / (KH * KW);
                const int rem = k - ci * (KH * KW);
                const int ky = rem / KW;
                const int kx = rem - ky * KW;
                const int oy = spatial / out_width;
                const int ox = spatial - oy * out_width;
                const int64_t input_offset =
                    static_cast<int64_t>(batch) * CIN * height * width +
                    static_cast<int64_t>(ci) * height * width +
                    static_cast<int64_t>(oy + ky) * width + (ox + kx);
                value = input[input_offset];
            }
            shared_a[m][kk] = __float_to_tf32(value);
        }

        // Stage the [K, output-channel] weight tile.
        for (int q = tid; q < WMMA_K * TILE_N; q += blockDim.x) {
            const int kk = q / TILE_N;
            const int n = q - kk * TILE_N;
            const int k = k_base + kk;
            float value = 0.0f;
            if (k < K_TOTAL) {
                value = weight[static_cast<int64_t>(n) * K_TOTAL + k];
            }
            shared_b[kk][n] = __float_to_tf32(value);
        }

        __syncthreads();

        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K,
                 precision::tf32, row_major> b_frag;
        load_matrix_sync(b_frag, &shared_b[0][n_tile * WMMA_N], TILE_N);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m_tile = m_group * 8 + i;
            fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K,
                     precision::tf32, row_major> a_frag;
            load_matrix_sync(a_frag, &shared_a[m_tile * WMMA_M][0], WMMA_K);
            mma_sync(accum[i], a_frag, b_frag, accum[i]);
        }

        __syncthreads();
    }

    // WMMA produces [spatial, output-channel] tiles; scatter them into the
    // contiguous NCHW convolution result.
    const int lane = tid & 31;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m_tile = m_group * 8 + i;
        store_matrix_sync(&shared_c[warp][0][0], accum[i], WMMA_N, mem_row_major);
        __syncwarp();

        const int tile_spatial = spatial_base + m_tile * WMMA_M;
        for (int idx = lane; idx < WMMA_M * WMMA_N; idx += 32) {
            const int r = idx / WMMA_N;
            const int c = idx - r * WMMA_N;
            const int spatial = tile_spatial + r;
            if (spatial < plane_size) {
                const int out_channel = n_tile * WMMA_N + c;
                output[(static_cast<int64_t>(batch) * COUT + out_channel) *
                           plane_size +
                       spatial] = shared_c[warp][r][c];
            }
        }
        __syncwarp();
    }
}

torch::Tensor conv_cuda(torch::Tensor input, torch::Tensor weight) {
    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    constexpr int out_channels = 64;
    const int out_height = height - 2;
    const int out_width = width - 2;
    const int64_t plane_size = static_cast<int64_t>(out_height) * out_width;

    auto output = torch::empty(
        {batch, out_channels, out_height, out_width}, input.options());

    constexpr int tile_m = 256;
    const dim3 grid(
        static_cast<unsigned int>((plane_size + tile_m - 1) / tile_m),
        static_cast<unsigned int>(batch));
    implicit_gemm_tf32_kernel<16, 64, 3, 3>
        <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            output.data_ptr<float>(),
            height,
            width,
            out_height,
            out_width,
            plane_size);

    return output;
}

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int64_t plane_size,
    int channels) {
    int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= total_positions) {
        return;
    }

    int64_t batch = pos / plane_size;
    int64_t spatial = pos - batch * plane_size;
    int64_t base = batch * channels * plane_size + spatial;

    float minimum = raw[base] + bias[0];
    bool has_nan = isnan(minimum);

    for (int c = 1; c < channels; ++c) {
        float value = raw[base + static_cast<int64_t>(c) * plane_size] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else if (value < minimum) {
            minimum = value;
        }
    }

    float result = has_nan ? nanf("") : minimum;
    out[pos] = tanhf(tanhf(result));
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
    name="implicit_gemm_tf32_conv",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _cuda_module.conv_cuda(x, self.conv.weight)
        return _cuda_module.postprocess_cuda(raw, self.conv.bias)
