import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor conv_min_double_tanh(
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

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int64_t total,
    int batch,
    int in_channels,
    int in_h,
    int in_w,
    int out_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int reduction_size,
    int spatial_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int n = static_cast<int>(idx % spatial_size);
    const int k = static_cast<int>((idx / spatial_size) % reduction_size);
    const int b = static_cast<int>(
        idx / (static_cast<int64_t>(spatial_size) * reduction_size));

    const int ow = n % out_w;
    const int oh = n / out_w;
    const int kernel_area = kernel_h * kernel_w;
    const int c = k / kernel_area;
    const int rem = k - c * kernel_area;
    const int kh = rem / kernel_w;
    const int kw = rem % kernel_w;

    const int ih = oh * stride_h - pad_h + kh * dilation_h;
    const int iw = ow * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
        const int64_t input_idx =
            ((static_cast<int64_t>(b) * in_channels + c) * in_h + ih) *
                in_w + iw;
        value = x[input_idx];
    }
    columns[idx] = value;
}

__global__ void postprocess_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int channels,
    int spatial_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int batch_idx = static_cast<int>(idx / spatial_size);
    const int spatial_idx = static_cast<int>(idx % spatial_size);
    const int64_t base =
        static_cast<int64_t>(batch_idx) * channels * spatial_size + spatial_idx;

    float min_val = conv_out[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float val =
            conv_out[base + static_cast<int64_t>(c) * spatial_size] + bias[c];
        if (isnan(val)) {
            min_val = val;
            break;
        }
        if (val < min_val) {
            min_val = val;
        }
    }

    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor conv_min_double_tanh(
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
                "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "expected NCHW input and OIHW weights");
    TORCH_CHECK(weight.size(1) == x.size(1),
                "this implementation expects groups=1");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int in_channels = static_cast<int>(x.size(1));
    const int in_h = static_cast<int>(x.size(2));
    const int in_w = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int out_h = static_cast<int>(
        (in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) /
            stride_h + 1);
    const int out_w = static_cast<int>(
        (in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) /
            stride_w + 1);
    const int spatial_size = out_h * out_w;
    const int reduction_size = in_channels * kernel_h * kernel_w;

    auto conv_out =
        torch::empty({batch, out_channels, out_h, out_w}, x.options());
    auto out = torch::empty({batch, 1, out_h, out_w}, x.options());
    auto columns =
        torch::empty({batch, reduction_size, spatial_size}, x.options());

    constexpr int threads = 256;
    const int64_t col_total =
        static_cast<int64_t>(batch) * reduction_size * spatial_size;
    const int col_blocks =
        static_cast<int>((col_total + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<col_blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        col_total,
        batch,
        in_channels,
        in_h,
        in_w,
        out_w,
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        reduction_size,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Treat columns as column-major [spatial_size, reduction_size],
    // weights as column-major [reduction_size, out_channels], and the
    // output as column-major [spatial_size, out_channels].
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;

    const cublasStatus_t status = cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        spatial_size,
        out_channels,
        reduction_size,
        &alpha,
        columns.data_ptr<float>(),
        CUDA_R_32F,
        spatial_size,
        static_cast<long long>(reduction_size) * spatial_size,
        weight.data_ptr<float>(),
        CUDA_R_32F,
        reduction_size,
        0,
        &beta,
        conv_out.data_ptr<float>(),
        CUDA_R_32F,
        spatial_size,
        static_cast<long long>(out_channels) * spatial_size,
        batch,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS convolution GEMM failed with status ", status);

    const int64_t out_total = static_cast<int64_t>(batch) * spatial_size;
    const int out_blocks =
        static_cast<int>((out_total + threads - 1) / threads);
    postprocess_kernel<<<out_blocks, threads, 0, stream>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        out_total,
        out_channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_conv_ext = load_inline(
    name="tf32_im2col_conv_min_tanh",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["conv_min_double_tanh"],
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
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return _conv_ext.conv_min_double_tanh(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.conv.bias.contiguous(),
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )
