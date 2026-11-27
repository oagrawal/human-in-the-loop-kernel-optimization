import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor conv_post_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cstdint>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t total,
    int64_t M,
    int64_t K,
    int64_t H,
    int64_t W,
    int64_t OH,
    int64_t OW,
    int64_t Cin,
    int64_t KH,
    int64_t KW,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;

    // The flattened output is laid out as M rows by K columns, which is
    // column-major K x M when consumed by cuBLAS.
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
         idx < total;
         idx += step) {
        const int64_t m = idx / K;
        const int64_t k = idx - m * K;

        const int64_t spatial = OH * OW;
        const int64_t n = m / spatial;
        const int64_t out_pos = m - n * spatial;
        const int64_t oy = out_pos / OW;
        const int64_t ox = out_pos - oy * OW;

        const int64_t kernel_area = KH * KW;
        const int64_t c = k / kernel_area;
        const int64_t kpos = k - c * kernel_area;
        const int64_t ky = kpos / KW;
        const int64_t kx = kpos - ky * KW;

        const int64_t iy = oy * stride_h - pad_h + ky * dilation_h;
        const int64_t ix = ox * stride_w - pad_w + kx * dilation_w;

        float value = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            const int64_t x_idx = ((n * Cin + c) * H + iy) * W + ix;
            value = x[x_idx];
        }
        col[idx] = value;
    }
}

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    float minimum = raw[idx] + bias[0];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        minimum = fminf(
            minimum,
            raw[static_cast<int64_t>(c) * total + idx] + bias[c]);
    }
    out[idx] = tanhf(tanhf(minimum));
}

torch::Tensor conv_post_cuda(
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
                "Expected CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "Expected float32 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "Expected contiguous tensors");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "Stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t N = x.size(0);
    const int64_t Cin = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t Cout = weight.size(0);
    const int64_t KH = weight.size(2);
    const int64_t KW = weight.size(3);

    const int64_t OH =
        (H + 2 * pad_h - dilation_h * (KH - 1) - 1) / stride_h + 1;
    const int64_t OW =
        (W + 2 * pad_w - dilation_w * (KW - 1) - 1) / stride_w + 1;
    TORCH_CHECK(OH > 0 && OW > 0, "Invalid convolution output dimensions");

    const int64_t M = N * OH * OW;
    const int64_t K = Cin * KH * KW;

    TORCH_CHECK(M <= INT_MAX && Cout <= INT_MAX && K <= INT_MAX,
                "Convolution dimensions exceed cuBLAS integer limits");
    TORCH_CHECK(weight.size(1) == Cin, "Input channel mismatch");

    auto col = at::empty({K, M}, x.options());
    auto raw = at::empty({Cout, M}, x.options());
    auto out = at::empty({N, 1, OH, OW}, x.options());

    constexpr int threads = 256;
    // Cap the grid and use a grid-stride loop for the large im2col tensor.
    int64_t im2col_blocks = (K * M + threads - 1) / threads;
    if (im2col_blocks > 65535) {
        im2col_blocks = 65535;
    }

    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    im2col_kernel<<<static_cast<unsigned int>(im2col_blocks), threads, 0, stream>>>(
        x.data_ptr<float>(),
        col.data_ptr<float>(),
        K * M,
        M,
        K,
        H,
        W,
        OH,
        OW,
        Cin,
        KH,
        KW,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // col is column-major K x M; weight's row-major Cout x K storage is
    // column-major K x Cout. The result is column-major M x Cout, equivalent
    // to channel-major Cout x M for the postprocessing kernel.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        at::cuda::getCurrentCUDABlasHandle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(M),
        static_cast<int>(Cout),
        static_cast<int>(K),
        &alpha,
        col.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(K),
        weight.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(K),
        &beta,
        raw.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(M),
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS GEMM failed with status ",
                static_cast<int>(status));

    const int post_blocks = static_cast<int>((M + threads - 1) / threads);
    fused_postprocess_kernel<<<post_blocks, threads, 0, stream>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        M,
        static_cast<int>(Cout));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_conv_post = load_inline(
    name="inline_conv_tf32_fused_post",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["conv_post_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _conv_post.conv_post_cuda(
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
