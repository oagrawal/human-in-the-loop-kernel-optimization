import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv_fused(torch::Tensor x,
                         torch::Tensor weight,
                         torch::Tensor bias);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int height,
    int width,
    int out_height,
    int out_width)
{
    // A block covers 128 output positions and all 64 output channels.
    __shared__ half sh_a[128 * 16];
    __shared__ half sh_b[64 * 16];
    __shared__ float sh_c[128 * 64];

    const int batch = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int m_tile = warp >> 2;
    const int n_tile = warp & 3;
    const int spatial_count = out_height * out_width;
    const int tile_start = blockIdx.x * 128;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // Each kernel tap is one 16-wide input-channel reduction.
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        for (int i = threadIdx.x; i < 128 * 16; i += 1024) {
            const int row = i / 16;
            const int channel = i % 16;
            const int p = tile_start + row;

            half value = __float2half(0.0f);
            if (p < spatial_count) {
                const int oy = p / out_width;
                const int ox = p % out_width;
                const int iy = oy + tap / 3;
                const int ix = ox + tap % 3;
                const int input_index =
                    ((batch * 16 + channel) * height + iy) * width + ix;
                value = __float2half_rn(x[input_index]);
            }
            sh_a[i] = value;
        }

        // Row-major [output channel, input channel], interpreted below as
        // column-major [input channel, output channel].
        for (int i = threadIdx.x; i < 64 * 16; i += 1024) {
            const int channel_out = i / 16;
            const int channel_in = i % 16;
            const int weight_index =
                (channel_out * 16 + channel_in) * 9 + tap;
            sh_b[i] = __float2half_rn(weight[weight_index]);
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half,
                       wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half,
                       wmma::col_major> b_frag;

        wmma::load_matrix_sync(a_frag, sh_a + m_tile * 16 * 16, 16);
        wmma::load_matrix_sync(b_frag, sh_b + n_tile * 16 * 16, 16);
        wmma::mma_sync(acc, a_frag, b_frag, acc);

        // All warps must finish reading the shared tiles before they are reused.
        __syncthreads();
    }

    wmma::store_matrix_sync(
        sh_c + m_tile * 16 * 64 + n_tile * 16,
        acc,
        64,
        wmma::mem_row_major);

    __syncthreads();

    if (threadIdx.x < 128) {
        const int row = threadIdx.x;
        const int p = tile_start + row;

        if (p < spatial_count) {
            float min_value = CUDART_INF_F;
            #pragma unroll
            for (int channel = 0; channel < 64; ++channel) {
                const float value =
                    sh_c[row * 64 + channel] + bias[channel];
                min_value = fminf(min_value, value);
            }

            out[batch * spatial_count + p] = tanhf(tanhf(min_value));
        }
    }
}

torch::Tensor conv_fused(torch::Tensor x,
                         torch::Tensor weight,
                         torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "This kernel expects float32 tensors");
    TORCH_CHECK(x.size(1) == 16 && weight.size(0) == 64 &&
                weight.size(1) == 16 &&
                weight.size(2) == 3 && weight.size(3) == 3,
                "This kernel is specialized for Conv2d(16, 64, 3)");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    const int spatial_count = out_height * out_width;

    auto out = torch::empty(
        {batch, 1, out_height, out_width}, x.options());

    const dim3 grid((spatial_count + 127) / 128, batch);
    conv_min_tanh_kernel<<<grid, 1024, 0,
        at::cuda::getCurrentCUDAStream().stream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            height,
            width,
            out_height,
            out_width);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_extension = None


def _get_extension():
    global _extension
    if _extension is None:
        _extension = load_inline(
            name="fused_conv_min_tanh_wmma",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["conv_fused"],
            with_cuda=True,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_80"],
            verbose=False,
        )
    return _extension


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        ext = _get_extension()
        return ext.conv_fused(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )
