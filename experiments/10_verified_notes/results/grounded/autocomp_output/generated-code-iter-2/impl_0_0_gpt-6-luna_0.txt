import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_implicit_conv_cpp = r"""
#include <torch/extension.h>

torch::Tensor implicit_conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);
"""

_implicit_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

namespace {
constexpr int TM = 128;
constexpr int TN = 32;
constexpr int TK = 8;
constexpr int THREADS = 512;

// Round to TF32, then use a high/low decomposition to retain FP32 accuracy.
__device__ __forceinline__ float tf32_round(float x) {
    return __float_to_tf32(x);
}

__global__ void implicit_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int spatial,
    int reduction) {

    __shared__ __align__(32) float a_hi[TM * TK];
    __shared__ __align__(32) float a_lo[TM * TK];
    __shared__ __align__(32) float b_hi[TK * TN];
    __shared__ __align__(32) float b_lo[TK * TN];
    __shared__ __align__(32) float accum_tile[TM * TN];

    const int tid = threadIdx.x;
    const int batch = blockIdx.y;
    const int m_base = blockIdx.x * TM;
    const int n_base = blockIdx.z * TN;

    const int warp = tid >> 5;
    const int m_sub = (warp >> 1) * 16;
    const int n_sub = (warp & 1) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k_base = 0; k_base < reduction; k_base += TK) {
        for (int idx = tid; idx < TM * TK; idx += THREADS) {
            const int m = idx / TK;
            const int kk = idx % TK;
            const int pos = m_base + m;
            const int k = k_base + kk;

            float value = 0.0f;
            if (pos < spatial && k < reduction) {
                const int ic = k / (kernel_h * kernel_w);
                const int kernel_pos = k - ic * kernel_h * kernel_w;
                const int kh = kernel_pos / kernel_w;
                const int kw = kernel_pos - kh * kernel_w;
                const int oh = pos / out_w;
                const int ow = pos - oh * out_w;
                const int ih = oh * stride_h - pad_h + kh * dilation_h;
                const int iw = ow * stride_w - pad_w + kw * dilation_w;

                if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                    const int64_t input_offset =
                        ((static_cast<int64_t>(batch) * in_channels + ic) * in_h + ih) * in_w + iw;
                    value = x[input_offset];
                }
            }

            const float hi = tf32_round(value);
            a_hi[idx] = hi;
            a_lo[idx] = tf32_round(value - hi);
        }

        for (int idx = tid; idx < TK * TN; idx += THREADS) {
            const int kk = idx / TN;
            const int n = idx % TN;
            const int oc = n_base + n;
            const int k = k_base + kk;

            float value = 0.0f;
            if (oc < out_channels && k < reduction) {
                value = weight[static_cast<int64_t>(oc) * reduction + k];
            }

            const float hi = tf32_round(value);
            b_hi[idx] = hi;
            b_lo[idx] = tf32_round(value - hi);
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> a_frag_hi;
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> a_frag_lo;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> b_frag_hi;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                       wmma::row_major> b_frag_lo;

        wmma::load_matrix_sync(a_frag_hi, a_hi + m_sub * TK, TK);
        wmma::load_matrix_sync(a_frag_lo, a_lo + m_sub * TK, TK);
        wmma::load_matrix_sync(b_frag_hi, b_hi + n_sub, TN);
        wmma::load_matrix_sync(b_frag_lo, b_lo + n_sub, TN);

        wmma::mma_sync(acc, a_frag_hi, b_frag_hi, acc);
        wmma::mma_sync(acc, a_frag_lo, b_frag_hi, acc);
        wmma::mma_sync(acc, a_frag_hi, b_frag_lo, acc);

        __syncthreads();
    }

    wmma::store_matrix_sync(
        accum_tile + m_sub * TN + n_sub, acc, TN, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < TM * TN; idx += THREADS) {
        const int m = idx / TN;
        const int n = idx % TN;
        const int pos = m_base + m;
        const int oc = n_base + n;
        if (pos < spatial && oc < out_channels) {
            const int64_t output_offset =
                (static_cast<int64_t>(batch) * out_channels + oc) * spatial + pos;
            out[output_offset] = accum_tile[idx];
        }
    }
}
} // namespace

torch::Tensor implicit_conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int out_h =
        (in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_w =
        (in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int spatial = out_h * out_w;
    const int reduction = in_channels * kernel_h * kernel_w;

    auto out = torch::empty(
        {batch, out_channels, out_h, out_w}, x.options());

    const dim3 grid(
        (spatial + TM - 1) / TM,
        batch,
        (out_channels + TN - 1) / TN);

    implicit_conv_kernel<<<
        grid, THREADS, 0,
        at::cuda::getCurrentCUDAStream(x.get_device()).stream()>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            out.data_ptr<float>(),
            batch,
            in_channels,
            out_channels,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            static_cast<int>(stride_h),
            static_cast<int>(stride_w),
            static_cast<int>(pad_h),
            static_cast<int>(pad_w),
            static_cast<int>(dilation_h),
            static_cast<int>(dilation_w),
            spatial,
            reduction);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_implicit_conv = load_inline(
    name="implicit_gemm_conv_tf32x3",
    cpp_sources=_implicit_conv_cpp,
    cuda_sources=_implicit_conv_cuda,
    functions=["implicit_conv_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_80"],
    verbose=False,
)


_fused_postprocess_cpp = r"""
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t batch = idx / spatial;
    const int64_t pos = idx - batch * spatial;
    const int64_t base = batch * channels * spatial + pos;

    float minimum = raw[base] + bias[0];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value = raw[base + static_cast<int64_t>(c) * spatial] + bias[c];
        minimum = fminf(minimum, value);
    }

    out[idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t total = batch * spatial;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            spatial,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_min_tanh",
    cpp_sources=_fused_postprocess_cpp,
    cuda_sources=_fused_postprocess_cuda,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        raw = _implicit_conv.implicit_conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _fused_postprocess.fused_postprocess_cuda(raw, self.conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256, device="cuda")]


def get_init_inputs():
    return [16, 64, 3]
