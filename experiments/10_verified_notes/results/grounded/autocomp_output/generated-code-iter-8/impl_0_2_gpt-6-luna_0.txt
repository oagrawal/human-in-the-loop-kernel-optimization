import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_fused_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

constexpr int M_TILE = 128;
constexpr int N_TILE = 64;
constexpr int K_SIZE = 144;
constexpr int THREADS = 512;

__global__ void fused_conv_reduce_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int height,
    int width,
    int out_height,
    int out_width) {
    extern __shared__ float shared[];
    float* a_shared = shared;
    float* b_shared = a_shared + M_TILE * K_SIZE;
    float* c_shared = b_shared + N_TILE * K_SIZE;

    const int batch = blockIdx.y;
    const int spatial_size = out_height * out_width;
    const int64_t first_pixel = static_cast<int64_t>(blockIdx.x) * M_TILE;

    // Assemble the implicit-im2col activation tile and the weight tile.
    for (int i = threadIdx.x; i < M_TILE * K_SIZE; i += blockDim.x) {
        const int m = i / K_SIZE;
        const int k = i - m * K_SIZE;
        const int64_t p = first_pixel + m;
        float value = 0.0f;

        if (p < spatial_size) {
            const int oy = static_cast<int>(p / out_width);
            const int ox = static_cast<int>(p - static_cast<int64_t>(oy) * out_width);
            const int ky = k / 48;
            const int kx = (k % 48) / 16;
            const int ci = k % 16;

            const int64_t input_index =
                (((static_cast<int64_t>(batch) * height + oy + ky) * width
                    + ox + kx) * 16 + ci);
            value = x[input_index];
        }
        a_shared[i] = __float_to_tf32(value);
    }

    for (int i = threadIdx.x; i < N_TILE * K_SIZE; i += blockDim.x) {
        const int n = i / K_SIZE;
        const int k = i - n * K_SIZE;
        b_shared[i] = __float_to_tf32(weight[n * K_SIZE + k]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int m_group = warp >> 2;
    const int n_group = warp & 3;

    // Each warp computes one 16x16 output-channel/spatial tile at a time.
    // The 16 warps cover 4 spatial tiles by 4 channel tiles.
    for (int sub_m = 0; sub_m < 2; ++sub_m) {
        const int m_tile = m_group * 2 + sub_m;
        wmma::fragment<
            wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);

        for (int k0 = 0; k0 < K_SIZE; k0 += 8) {
            wmma::fragment<
                wmma::matrix_a, 16, 16, 8,
                wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<
                wmma::matrix_b, 16, 16, 8,
                wmma::precision::tf32, wmma::col_major> b_frag;

            wmma::load_matrix_sync(
                a_frag, a_shared + m_tile * 16 * K_SIZE + k0, K_SIZE);
            wmma::load_matrix_sync(
                b_frag,
                b_shared + n_group * 16 * K_SIZE + k0,
                K_SIZE,
                wmma::col_major);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }

        wmma::store_matrix_sync(
            c_shared + m_tile * 16 * N_TILE + n_group * 16,
            acc,
            N_TILE,
            wmma::mem_row_major);
    }
    __syncthreads();

    // Reduce all 64 biased channel values and apply the two tanh operations.
    const int m = threadIdx.x;
    if (m < M_TILE) {
        const int64_t p = first_pixel + m;
        if (p < spatial_size) {
            float minimum = CUDART_INF_F;
            const int c_base = m * N_TILE;
            #pragma unroll
            for (int c = 0; c < N_TILE; ++c) {
                minimum = fminf(minimum, c_shared[c_base + c] + bias[c]);
            }

            const float result = tanhf(tanhf(minimum));
            out[static_cast<int64_t>(batch) * spatial_size + p] = result;
        }
    }
}

torch::Tensor fused_conv_reduce_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected 4D input and weight tensors");
    TORCH_CHECK(x.size(1) == 16 && weight.size(0) == 64 &&
                weight.size(1) == 16 && weight.size(2) == 3 &&
                weight.size(3) == 3,
                "this fused kernel supports a 16-to-64 3x3 convolution");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                weight.is_contiguous(at::MemoryFormat::ChannelsLast),
                "input and weight must use channels-last memory format");

    const int batch = static_cast<int>(x.size(0));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_height = height - 2;
    const int out_width = width - 2;
    const int spatial_size = out_height * out_width;

    auto out = torch::empty(
        {batch, 1, out_height, out_width}, x.options());

    constexpr size_t shared_bytes =
        (M_TILE * K_SIZE + N_TILE * K_SIZE + M_TILE * N_TILE) * sizeof(float);

    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_conv_reduce_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
        configured = true;
    }

    const dim3 grid(
        (spatial_size + M_TILE - 1) / M_TILE,
        batch);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    fused_conv_reduce_kernel<<<grid, THREADS, shared_bytes, stream>>>(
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

_fused_op = load_inline(
    name="fused_conv_reduce_tf32_channels_last",
    cpp_sources=_fused_cpp,
    cuda_sources=_fused_cuda,
    functions=["fused_conv_reduce_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        return _fused_op.fused_conv_reduce_cuda(
            x, self.conv.weight, self.conv.bias
        )
