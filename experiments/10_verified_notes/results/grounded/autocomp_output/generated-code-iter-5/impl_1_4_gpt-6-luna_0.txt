import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_winograd_cpp = r"""
torch::Tensor winograd_postprocess_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_winograd_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <C10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float g_coeff(int r, int c) {
    if (r == 0) return c == 0 ? 1.0f : 0.0f;
    if (r == 1) return 0.5f;
    if (r == 2) return c == 1 ? -0.5f : 0.5f;
    return c == 2 ? 1.0f : 0.0f;
}

__device__ __forceinline__ float bt_coeff(int r, int c) {
    if (r == 0) return c == 0 ? 1.0f : (c == 2 ? -1.0f : 0.0f);
    if (r == 1) return (c == 1 || c == 2) ? 1.0f : 0.0f;
    if (r == 2) return c == 1 ? -1.0f : (c == 2 ? 1.0f : 0.0f);
    return c == 1 ? 1.0f : (c == 3 ? -1.0f : 0.0f);
}

__device__ __forceinline__ float at_coeff(int out_idx, int i) {
    if (out_idx == 0) return i < 3 ? 1.0f : 0.0f;
    return i == 1 ? 1.0f : (i >= 2 ? -1.0f : 0.0f);
}

__global__ void winograd_weight_transform_kernel(
    const float* __restrict__ weight,
    float* __restrict__ U) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int Cin = 16;
    constexpr int Cout = 64;
    constexpr int total = Cout * Cin * 16;
    if (idx >= total) return;

    const int oc = idx / (Cin * 16);
    const int rem = idx - oc * (Cin * 16);
    const int ic = rem / 16;
    const int p = rem - ic * 16;
    const int r = p / 4;
    const int s = p % 4;

    float sum = 0.0f;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float w = weight[((oc * Cin + ic) * 3 + a) * 3 + b];
            sum = fmaf(g_coeff(r, a) * w, g_coeff(s, b), sum);
        }
    }
    U[idx] = sum;
}

__global__ void winograd_f2x2_epilogue_kernel(
    const float* __restrict__ x,
    const float* __restrict__ U,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int groups_x,
    int groups_y) {
    constexpr int Cin = 16;
    constexpr int Cout = 64;

    // Ht is no longer needed after the input transform. Its storage is reused
    // for R after the Winograd products are complete.
    __shared__ float scratch[4 * 16 * 16];
    __shared__ float V[4 * 16 * 16];
    __shared__ float M[4 * 64 * 16];

    const int group_x = blockIdx.x % groups_x;
    const int group_y = blockIdx.x / groups_x;
    const int n = blockIdx.y;

    // First input-transform pass: H = d B.
    for (int q = threadIdx.x; q < 4 * 16 * 16; q += blockDim.x) {
        const int t = q / 256;
        const int rem = q - t * 256;
        const int c = rem / 16;
        const int row = (rem % 16) / 4;
        const int s = rem % 4;

        const int tile_x = group_x * 2 + (t & 1);
        const int tile_y = group_y * 2 + (t >> 1);
        const int iy = tile_y * 2 + row;

        float sum = 0.0f;
        if (iy < in_h) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ix = tile_x * 2 + j;
                if (ix < in_w) {
                    const int64_t offset =
                        ((int64_t)n * Cin + c) * in_h * in_w +
                        (int64_t)iy * in_w + ix;
                    sum = fmaf(x[offset], bt_coeff(s, j), sum);
                }
            }
        }
        scratch[q] = sum;
    }
    __syncthreads();

    // Second input-transform pass: V = B^T H.
    for (int q = threadIdx.x; q < 4 * 16 * 16; q += blockDim.x) {
        const int t = q / 256;
        const int rem = q - t * 256;
        const int c = rem / 16;
        const int r = (rem % 16) / 4;
        const int s = rem % 4;

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum = fmaf(
                bt_coeff(r, i),
                scratch[t * 256 + (c * 4 + i) * 4 + s],
                sum);
        }
        V[q] = sum;
    }
    __syncthreads();

    // Winograd-domain channel products for four neighboring output tiles.
    for (int q = threadIdx.x; q < 64 * 16; q += blockDim.x) {
        const int oc = q / 16;
        const int p = q % 16;
        float accum[4] = {0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int c = 0; c < Cin; ++c) {
            const float u = U[(oc * Cin + c) * 16 + p];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                accum[t] = fmaf(u, V[t * 256 + c * 16 + p], accum[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            M[t * 1024 + q] = accum[t];
        }
    }
    __syncthreads();

    // Inverse transform, with bias, into the reused scratch storage.
    for (int q = threadIdx.x; q < 4 * 64 * 4; q += blockDim.x) {
        const int t = q / 256;
        const int rem = q - t * 256;
        const int oc = rem / 4;
        const int pixel = rem % 4;
        const int out_r = pixel / 2;
        const int out_s = pixel % 2;

        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float coeff = at_coeff(out_r, r) * at_coeff(out_s, s);
                sum = fmaf(coeff, M[t * 1024 + oc * 16 + r * 4 + s], sum);
            }
        }
        scratch[t * 256 + oc * 4 + pixel] = sum + bias[oc];
    }
    __syncthreads();

    // Reduce channels and apply the two tanh operations.
    if (threadIdx.x < 16) {
        const int t = threadIdx.x / 4;
        const int pixel = threadIdx.x % 4;
        float minimum = CUDART_INF_F;

        #pragma unroll
        for (int oc = 0; oc < Cout; ++oc) {
            minimum = fminf(minimum, scratch[t * 256 + oc * 4 + pixel]);
        }

        const int tile_x = group_x * 2 + (t & 1);
        const int tile_y = group_y * 2 + (t >> 1);
        const int ox = tile_x * 2 + (pixel % 2);
        const int oy = tile_y * 2 + (pixel / 2);
        if (ox < out_w && oy < out_h) {
            const int64_t offset = (int64_t)n * out_h * out_w +
                                   (int64_t)oy * out_w + ox;
            out[offset] = tanhf(tanhf(minimum));
        }
    }
}

torch::Tensor winograd_postprocess_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
    const int batch = static_cast<int>(x.size(0));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_h = in_h - 2;
    const int out_w = in_w - 2;
    const int tiles_x = (out_w + 1) / 2;
    const int tiles_y = (out_h + 1) / 2;
    const int groups_x = (tiles_x + 1) / 2;
    const int groups_y = (tiles_y + 1) / 2;

    auto U = torch::empty({64, 16, 16}, weight.options());
    auto out = torch::empty({batch, 1, out_h, out_w}, x.options());

    constexpr int threads = 256;
    const int weight_blocks = (64 * 16 * 16 + threads - 1) / threads;
    const dim3 grid(groups_x * groups_y, batch);
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    winograd_weight_transform_kernel<<<weight_blocks, threads, 0, stream>>>(
        weight.data_ptr<float>(), U.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    winograd_f2x2_epilogue_kernel<<<grid, threads, 0, stream>>>(
        x.data_ptr<float>(),
        U.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch,
        in_h,
        in_w,
        out_h,
        out_w,
        groups_x,
        groups_y);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_winograd = load_inline(
    name="winograd_f2x2_postprocess_a100",
    cpp_sources=_winograd_cpp,
    cuda_sources=_winograd_cuda,
    functions=["winograd_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # Specialized for contiguous FP32 input and a 16 -> 64, 3x3,
        # stride-1, unpadded convolution.
        x = x.contiguous()
        return _winograd.winograd_postprocess_cuda(
            x,
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
        )
