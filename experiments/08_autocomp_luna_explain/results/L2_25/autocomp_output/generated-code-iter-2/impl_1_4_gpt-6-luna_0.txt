import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_conv_bias_min_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_conv_bias_min(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected x [N,C,H,W], weight [Cout,Cin,Kh,Kw], bias [Cout]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(weight.size(1) == x.size(1) &&
                bias.size(0) == weight.size(0),
                "incompatible convolution dimensions");

    return fused_conv_bias_min_cuda(
        x, weight, bias, stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

__global__ void conv_tf32x3_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ conv,
    int64_t cin,
    int64_t hin,
    int64_t win,
    int64_t cout,
    int64_t hout,
    int64_t wout,
    int64_t kh,
    int64_t kw,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t m_padded,
    int64_t c_padded,
    int64_t reduction)
{
    // Each warp computes a 16x16 implicit-GEMM tile for one batch element.
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) * 16;
    const int64_t n0 = static_cast<int64_t>(blockIdx.y) * 16;
    const int64_t batch = static_cast<int64_t>(blockIdx.z);
    const int lane = threadIdx.x;

    __shared__ __align__(32) float a_hi[16 * 8];
    __shared__ __align__(32) float a_lo[16 * 8];
    __shared__ __align__(32) float b_hi[8 * 16];
    __shared__ __align__(32) float b_lo[8 * 16];

    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> ah_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> al_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> bh_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> bl_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int64_t k0 = 0; k0 < reduction; k0 += 8) {
        for (int idx = lane; idx < 16 * 8; idx += 32) {
            const int row = idx / 8;
            const int kk = idx % 8;
            const int64_t m = m0 + row;
            const int64_t k = k0 + kk;
            float v = 0.0f;

            if (m < hout * wout && k < reduction) {
                const int64_t ic = k / (kh * kw);
                const int64_t rem = k - ic * kh * kw;
                const int64_t ky = rem / kw;
                const int64_t kx = rem - ky * kw;
                const int64_t iy =
                    (m / wout) * stride_h - pad_h + ky * dilation_h;
                const int64_t ix =
                    (m % wout) * stride_w - pad_w + kx * dilation_w;

                if (iy >= 0 && iy < hin && ix >= 0 && ix < win) {
                    const int64_t offset =
                        ((batch * cin + ic) * hin + iy) * win + ix;
                    v = x[offset];
                }
            }

            const float hi = __float_to_tf32(v);
            a_hi[idx] = hi;
            a_lo[idx] = __float_to_tf32(v - hi);
        }

        for (int idx = lane; idx < 8 * 16; idx += 32) {
            const int kk = idx / 16;
            const int col = idx % 16;
            const int64_t k = k0 + kk;
            const int64_t oc = n0 + col;
            float v = 0.0f;

            if (k < reduction && oc < cout) {
                v = weight[oc * reduction + k];
            }

            const float hi = __float_to_tf32(v);
            b_hi[idx] = hi;
            b_lo[idx] = __float_to_tf32(v - hi);
        }

        __syncwarp();

        wmma::load_matrix_sync(ah_frag, a_hi, 8);
        wmma::load_matrix_sync(al_frag, a_lo, 8);
        wmma::load_matrix_sync(bh_frag, b_hi, 16);
        wmma::load_matrix_sync(bl_frag, b_lo, 16);

        // Approximate (Ah + Al)(Bh + Bl), omitting Al*Bl.
        wmma::mma_sync(acc, ah_frag, bh_frag, acc);
        wmma::mma_sync(acc, ah_frag, bl_frag, acc);
        wmma::mma_sync(acc, al_frag, bh_frag, acc);

        __syncwarp();
    }

    float* tile_out =
        conv + ((batch * m_padded + m0) * c_padded + n0);
    wmma::store_matrix_sync(tile_out, acc, c_padded, wmma::mem_row_major);
}

__global__ void bias_min_double_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int64_t m_padded,
    int64_t channels,
    int64_t c_padded)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (p >= total) {
        return;
    }

    const int64_t batch = p / spatial;
    const int64_t position = p - batch * spatial;
    const int64_t conv_base = (batch * m_padded + position) * c_padded;

    float local_min = CUDART_INF_F;
    int local_nan = 0;

    for (int64_t c = lane; c < channels; c += 32) {
        const float v = conv[conv_base + c] + bias[c];
        if (isnan(v)) {
            local_nan = 1;
        } else {
            local_min = fminf(local_min, v);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_min = fminf(
            local_min, __shfl_down_sync(0xffffffff, local_min, offset));
        local_nan |= __shfl_down_sync(0xffffffff, local_nan, offset);
    }

    if (lane == 0) {
        const float minimum = local_nan ? CUDART_NAN_F : local_min;
        out[p] = tanhf(tanhf(minimum));
    }
}

torch::Tensor fused_conv_bias_min_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    const int64_t n = x.size(0);
    const int64_t cin = x.size(1);
    const int64_t hin = x.size(2);
    const int64_t win = x.size(3);
    const int64_t cout = weight.size(0);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);

    const int64_t hout =
        (hin + 2 * pad_h - dilation_h * (kh - 1) - 1) / stride_h + 1;
    const int64_t wout =
        (win + 2 * pad_w - dilation_w * (kw - 1) - 1) / stride_w + 1;
    const int64_t m = hout * wout;
    const int64_t reduction = cin * kh * kw;
    const int64_t m_padded = ((m + 15) / 16) * 16;
    const int64_t c_padded = ((cout + 15) / 16) * 16;

    auto conv = torch::empty({n, m_padded, c_padded}, x.options());
    auto out = torch::empty({n, 1, hout, wout}, x.options());

    const dim3 conv_grid(
        static_cast<unsigned int>((m + 15) / 16),
        static_cast<unsigned int>((cout + 15) / 16),
        static_cast<unsigned int>(n));

    conv_tf32x3_kernel<<<conv_grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        conv.data_ptr<float>(),
        cin, hin, win, cout, hout, wout, kh, kw,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        m_padded, c_padded, reduction);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t total = n * m;
    const int blocks = static_cast<int>((total + 3) / 4);
    bias_min_double_tanh_kernel<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total, m, m_padded, cout, c_padded);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_ops = load_inline(
    name="inline_tf32x3_conv_bias_min",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_conv_bias_min"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_ops.fused_conv_bias_min(
            x,
            self.conv.weight,
            self.conv.bias,
            int(self.conv.stride[0]),
            int(self.conv.stride[1]),
            int(self.conv.padding[0]),
            int(self.conv.padding[1]),
            int(self.conv.dilation[0]),
            int(self.conv.dilation[1]),
        )
