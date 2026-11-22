import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_bias_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor conv_bias_min_tanh(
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
                "expected x [N,C,H,W], weight [O,C,KH,KW], bias [O]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(x.device() == weight.device() && x.device() == bias.device(),
                "x, weight, and bias must be on the same device");
    TORCH_CHECK(x.size(1) == weight.size(1) && bias.size(0) == weight.size(0),
                "incompatible channel dimensions");

    return conv_bias_min_tanh_cuda(
        x, weight, bias,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits.h>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int64_t total,
    int K,
    int C,
    int H,
    int W,
    int Hout,
    int Wout,
    int Kh,
    int Kw,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int k = static_cast<int>(idx % K);
    const int64_t m = idx / K;

    const int64_t spatial = static_cast<int64_t>(Hout) * Wout;
    const int n = static_cast<int>(m / spatial);
    const int out_pos = static_cast<int>(m % spatial);
    const int oy = out_pos / Wout;
    const int ox = out_pos % Wout;

    const int kw = k % Kw;
    const int kh = (k / Kw) % Kh;
    const int ci = k / (Kw * Kh);

    const int iy = oy * stride_h - pad_h + kh * dilation_h;
    const int ix = ox * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (ci < C && iy >= 0 && iy < H && ix >= 0 && ix < W) {
        const int64_t x_idx =
            ((static_cast<int64_t>(n) * C + ci) * H + iy) * W + ix;
        value = x[x_idx];
    }
    columns[idx] = value;
}

__global__ void bias_min_double_tanh_kernel(
    const float* __restrict__ gemm,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t M,
    int channels) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= M) {
        return;
    }

    float local_min = CUDART_INF_F;
    int local_index = INT_MAX;
    int has_nan = 0;

    for (int c = lane; c < channels; c += 32) {
        const float value = gemm[row * channels + c] + bias[c];
        if (isnan(value)) {
            has_nan = 1;
        } else if (value < local_min ||
                   (value == local_min && c < local_index)) {
            local_min = value;
            local_index = c;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_index = __shfl_down_sync(mask, local_index, offset);
        const int other_nan = __shfl_down_sync(mask, has_nan, offset);

        if (other_min < local_min ||
            (other_min == local_min && other_index < local_index)) {
            local_min = other_min;
            local_index = other_index;
        }
        has_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = has_nan ? nanf("") : local_min;
        out[row] = tanhf(tanhf(minimum));
    }
}

torch::Tensor conv_bias_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int N = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int O = static_cast<int>(weight.size(0));
    const int Kh = static_cast<int>(weight.size(2));
    const int Kw = static_cast<int>(weight.size(3));

    const int Hout =
        (H + 2 * pad_h - dilation_h * (Kh - 1) - 1) / stride_h + 1;
    const int Wout =
        (W + 2 * pad_w - dilation_w * (Kw - 1) - 1) / stride_w + 1;

    TORCH_CHECK(Hout > 0 && Wout > 0,
                "convolution output must be non-empty");

    const int K = C * Kh * Kw;
    const int64_t M = static_cast<int64_t>(N) * Hout * Wout;
    TORCH_CHECK(M <= INT_MAX && K <= INT_MAX && O <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    auto columns = torch::empty({M, K}, x.options());
    auto gemm = torch::empty({M, O}, x.options());
    auto out = torch::empty({N, 1, Hout, Wout}, x.options());

    constexpr int threads = 256;
    const int64_t col_count = M * K;
    const int col_blocks = static_cast<int>((col_count + threads - 1) / threads);

    im2col_kernel<<<col_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        col_count, K, C, H, W, Hout, Wout, Kh, Kw,
        static_cast<int>(stride_h), static_cast<int>(stride_w),
        static_cast<int>(pad_h), static_cast<int>(pad_w),
        static_cast<int>(dilation_h), static_cast<int>(dilation_w));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Row-major weight [O,K] and columns [M,K] are viewed as column-major
    // [K,O] and [K,M]. The resulting column-major [O,M] is row-major [M,O].
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        at::cuda::getCurrentCUDABlasHandle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        O,
        static_cast<int>(M),
        K,
        &alpha,
        weight.data_ptr<float>(),
        CUDA_R_32F,
        K,
        columns.data_ptr<float>(),
        CUDA_R_32F,
        K,
        &beta,
        gemm.data_ptr<float>(),
        CUDA_R_32F,
        O,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");

    const int post_blocks = static_cast<int>((M + 3) / 4);
    bias_min_double_tanh_kernel<<<
        post_blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            gemm.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            M,
            O);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_ops = load_inline(
    name="inline_tf32_conv_bias_min_double_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_bias_min_tanh"],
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
        return _fused_ops.conv_bias_min_tanh(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
