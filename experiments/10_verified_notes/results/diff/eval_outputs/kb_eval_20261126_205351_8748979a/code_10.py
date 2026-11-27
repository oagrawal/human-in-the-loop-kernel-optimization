import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh", &fused_conv_min_tanh);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int total_positions,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int out_height,
    int out_width,
    int kernel_height,
    int kernel_width)
{
    // One warp computes a 16-position by 16-channel tile.
    const int lane = threadIdx.x;
    const int position_base = blockIdx.x * 16;
    const int reduction_size = in_channels * kernel_height * kernel_width;
    const int output_plane = out_height * out_width;

    __shared__ __align__(32) float a_tile[16 * 8];
    __shared__ __align__(32) float b_tile[8 * 16];
    __shared__ __align__(32) float c_tile[16 * 16];

    float minima[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        minima[i] = INFINITY;
    }

    for (int channel_base = 0; channel_base < out_channels; channel_base += 16) {
        wmma::fragment<
            wmma::accumulator, 16, 16, 8, float> accum;
        wmma::fill_fragment(accum, 0.0f);

        for (int k_base = 0; k_base < reduction_size; k_base += 8) {
            // Load the implicit-im2col activation tile.
            for (int idx = lane; idx < 16 * 8; idx += 32) {
                const int m = idx / 8;
                const int kk = idx % 8;
                const int k = k_base + kk;
                float value = 0.0f;

                const int position = position_base + m;
                if (position < total_positions && k < reduction_size) {
                    const int batch = position / output_plane;
                    const int spatial = position - batch * output_plane;
                    const int oy = spatial / out_width;
                    const int ox = spatial - oy * out_width;

                    const int kernel_plane = kernel_height * kernel_width;
                    const int ic = k / kernel_plane;
                    const int kernel_offset = k - ic * kernel_plane;
                    const int ky = kernel_offset / kernel_width;
                    const int kx = kernel_offset - ky * kernel_width;

                    const int input_offset =
                        ((batch * in_channels + ic) * height + oy + ky) * width
                        + ox + kx;
                    value = x[input_offset];
                }
                a_tile[idx] = value;
            }

            // Load the corresponding row-major weight tile.
            for (int idx = lane; idx < 8 * 16; idx += 32) {
                const int kk = idx / 16;
                const int n = idx % 16;
                const int k = k_base + kk;
                const int oc = channel_base + n;
                float value = 0.0f;

                if (k < reduction_size && oc < out_channels) {
                    value = weight[oc * reduction_size + k];
                }
                b_tile[idx] = value;
            }

            __syncwarp();

            wmma::fragment<
                wmma::matrix_a, 16, 16, 8,
                wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<
                wmma::matrix_b, 16, 16, 8,
                wmma::precision::tf32, wmma::row_major> b_frag;

            wmma::load_matrix_sync(a_frag, a_tile, 8);
            wmma::load_matrix_sync(b_frag, b_tile, 16);
            wmma::mma_sync(accum, a_frag, b_frag, accum);
            __syncwarp();
        }

        wmma::store_matrix_sync(c_tile, accum, 16, wmma::mem_row_major);
        __syncwarp();

        // Reduce the 16 channels for each of this tile's 16 positions.
        // Each half-warp handles one row; each lane handles one channel.
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + lane / 16;
            const int channel_in_tile = lane % 16;
            const int oc = channel_base + channel_in_tile;

            float value = c_tile[row * 16 + channel_in_tile];
            if (oc < out_channels) {
                value += bias[oc];
            } else {
                value = INFINITY;
            }

            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(
                    0xffffffff, value, offset, 16);
                value = fminf(value, other);
            }

            if (channel_in_tile == 0) {
                minima[j] = fminf(minima[j], value);
            }
        }
        __syncwarp();
    }

    if ((lane % 16) == 0) {
        const int row_parity = lane / 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int position = position_base + 2 * j + row_parity;
            if (position < total_positions) {
                const float v = tanhf(tanhf(minima[j]));
                out[position] = v;
            }
        }
    }
}

torch::Tensor fused_conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weights, and 1D bias");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_height = static_cast<int>(weight.size(2));
    const int kernel_width = static_cast<int>(weight.size(3));

    TORCH_CHECK(static_cast<int>(weight.size(1)) == in_channels,
                "weight and input channel counts must match");
    TORCH_CHECK(static_cast<int>(bias.numel()) == out_channels,
                "bias size must match output channels");
    TORCH_CHECK(height >= kernel_height && width >= kernel_width,
                "kernel must fit within the input");

    const int out_height = height - kernel_height + 1;
    const int out_width = width - kernel_width + 1;
    const int total_positions = batch * out_height * out_width;

    auto out = torch::empty(
        {batch, 1, out_height, out_width}, x.options());

    if (total_positions > 0) {
        const int blocks = (total_positions + 15) / 16;
        fused_conv_min_tanh_kernel<<<
            blocks, 32, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
                x.data_ptr<float>(),
                weight.data_ptr<float>(),
                bias.data_ptr<float>(),
                out.data_ptr<float>(),
                total_positions,
                in_channels,
                out_channels,
                height,
                width,
                out_height,
                out_width,
                kernel_height,
                kernel_width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="fused_conv_min_tanh_tf32",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self._fused = _get_extension()

    def forward(self, x):
        x = x.contiguous()
        return self._fused.fused_conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
