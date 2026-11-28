import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor conv_min_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t total,
    int channels,
    int height,
    int width,
    int out_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int k_size,
    int spatial_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // Physical layout [Q, K], interpreted by cuBLAS as column-major [K, Q].
    const int k = static_cast<int>(idx % k_size);
    const int q = static_cast<int>(idx / k_size);
    const int batch = q / spatial_size;
    const int p = q - batch * spatial_size;
    const int out_y = p / out_w;
    const int out_x = p - out_y * out_w;

    const int kernel_area = kernel_h * kernel_w;
    const int channel = k / kernel_area;
    const int kernel_pos = k - channel * kernel_area;
    const int kernel_y = kernel_pos / kernel_w;
    const int kernel_x = kernel_pos - kernel_y * kernel_w;

    const int in_y = out_y * stride_h - pad_h + kernel_y * dilation_h;
    const int in_x = out_x * stride_w - pad_w + kernel_x * dilation_w;

    float value = 0.0f;
    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
        const int64_t input_idx =
            ((static_cast<int64_t>(batch) * channels + channel) * height + in_y)
            * width + in_x;
        value = x[input_idx];
    }
    col[idx] = value;
}

__global__ void postprocess_spatial_major_kernel(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int total_positions,
    int channels) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= total_positions) return;

    float min_val = gemm_out[static_cast<int64_t>(q) * channels] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float val =
            gemm_out[static_cast<int64_t>(q) * channels + c] + bias[c];
        if (isnan(val)) {
            min_val = val;
            break;
        }
        if (val < min_val) min_val = val;
    }

    out[q] = tanhf(tanhf(min_val));
}

torch::Tensor conv_min_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "all inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "all inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int spatial_size = out_h * out_w;
    const int total_positions = batch * spatial_size;
    const int k_size = in_channels * kernel_h * kernel_w;
    const int64_t im2col_elements =
        static_cast<int64_t>(total_positions) * k_size;

    auto col = torch::empty({total_positions, k_size}, x.options());
    auto gemm_out = torch::empty({total_positions, out_channels}, x.options());
    auto out = torch::empty({batch, 1, out_h, out_w}, x.options());

    constexpr int threads = 256;
    const int64_t im2col_blocks =
        (im2col_elements + threads - 1) / threads;
    im2col_kernel<<<im2col_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        col.data_ptr<float>(),
        im2col_elements,
        in_channels,
        height,
        width,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        k_size,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    cublasStatus_t status = cublasSetStream(handle, stream);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasSetStream failed");

    // Ensure the SGEMM uses full-precision FP32 arithmetic.
    cublasMath_t previous_math_mode;
    status = cublasGetMathMode(handle, &previous_math_mode);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasGetMathMode failed");
    status = cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cublasSetMathMode failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Weight is viewed as column-major [K, O], col as [K, Q].
    // The result is column-major [O, Q], physically stored as [Q, O].
    const cublasStatus_t gemm_status = cublasSgemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        out_channels,
        total_positions,
        k_size,
        &alpha,
        weight.data_ptr<float>(),
        k_size,
        col.data_ptr<float>(),
        k_size,
        &beta,
        gemm_out.data_ptr<float>(),
        out_channels);

    const cublasStatus_t restore_status =
        cublasSetMathMode(handle, previous_math_mode);
    TORCH_CHECK(gemm_status == CUBLAS_STATUS_SUCCESS, "cublasSgemm failed");
    TORCH_CHECK(restore_status == CUBLAS_STATUS_SUCCESS,
                "failed to restore cuBLAS math mode");

    const int post_blocks = (total_positions + threads - 1) / threads;
    postprocess_spatial_major_kernel<<<
        post_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        gemm_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        out_channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_conv_ext = load_inline(
    name="inline_im2col_fp32_conv_min",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["conv_min_cuda"],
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
        return _conv_ext.conv_min_cuda(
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
