import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>

__global__ void im2col_kernel(
    const float* __restrict__ input,
    float* __restrict__ columns,
    int channels,
    int height,
    int width,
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
    int64_t positions,
    int64_t k_size,
    int64_t total)
{
    const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x
                    + threadIdx.x;
    if (q >= total) return;

    // The linear buffer is row-major [positions, K], equivalently
    // column-major [K, positions] for cuBLAS.
    const int64_t m = q / k_size;
    const int64_t k = q - m * k_size;

    const int kernel_x = static_cast<int>(k % kernel_w);
    const int kernel_y = static_cast<int>((k / kernel_w) % kernel_h);
    const int channel = static_cast<int>(k / (kernel_h * kernel_w));

    const int out_x = static_cast<int>(m % out_w);
    const int out_y = static_cast<int>((m / out_w) % out_h);
    const int batch = static_cast<int>(
        m / (static_cast<int64_t>(out_h) * out_w));

    const int in_y = out_y * stride_h - pad_h + kernel_y * dilation_h;
    const int in_x = out_x * stride_w - pad_w + kernel_x * dilation_w;

    float value = 0.0f;
    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
        const int64_t input_index =
            ((static_cast<int64_t>(batch) * channels + channel) * height + in_y)
            * width + in_x;
        value = input[input_index];
    }

    columns[q] = value;
}

__global__ void post_kernel(
    const float* __restrict__ gemm_output,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t positions)
{
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x
                    + threadIdx.x;
    if (m >= positions) return;

    // GEMM output is row-major [positions, channels].
    float minimum = gemm_output[m * channels] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value = gemm_output[m * channels + c] + bias[c];
        minimum = fminf(minimum, value);
    }
    output[m] = tanhf(tanhf(minimum));
}

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "tensors must be CUDA");
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device(),
                "tensors must be on the same CUDA device");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1D bias");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(weight.size(1) == in_channels,
                "weight/input channel mismatch");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias/channel mismatch");

    const int out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "convolution output must be nonempty");

    const int64_t positions = static_cast<int64_t>(batch) * out_h * out_w;
    const int64_t k_size =
        static_cast<int64_t>(in_channels) * kernel_h * kernel_w;
    TORCH_CHECK(positions <= INT_MAX && k_size <= INT_MAX,
                "convolution dimensions exceed cuBLAS integer limits");

    // This contiguous [positions, K] storage is interpreted by cuBLAS as
    // column-major [K, positions].
    auto columns = torch::empty({positions, k_size}, input.options());
    auto gemm_output = torch::empty({positions, out_channels}, input.options());
    auto output = torch::empty({batch, 1, out_h, out_w}, input.options());

    constexpr int threads = 256;
    const int64_t im2col_total = positions * k_size;
    const int im2col_blocks =
        static_cast<int>((im2col_total + threads - 1) / threads);

    im2col_kernel<<<im2col_blocks, threads, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        columns.data_ptr<float>(),
        in_channels, height, width, out_h, out_w, kernel_h, kernel_w,
        static_cast<int>(stride_h), static_cast<int>(stride_w),
        static_cast<int>(pad_h), static_cast<int>(pad_w),
        static_cast<int>(dilation_h), static_cast<int>(dilation_w),
        positions, k_size, im2col_total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Weight storage is row-major [out_channels, K], equivalent to
    // column-major [K, out_channels]. The result is stored as row-major
    // [positions, out_channels].
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");

    cublasMath_t old_math_mode;
    TORCH_CHECK(cublasGetMathMode(handle, &old_math_mode) == CUBLAS_STATUS_SUCCESS,
                "cublasGetMathMode failed");
    TORCH_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasSetMathMode failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t gemm_status = cublasSgemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        out_channels,
        static_cast<int>(positions),
        static_cast<int>(k_size),
        &alpha,
        weight.data_ptr<float>(),
        static_cast<int>(k_size),
        columns.data_ptr<float>(),
        static_cast<int>(k_size),
        &beta,
        gemm_output.data_ptr<float>(),
        out_channels);

    const cublasStatus_t restore_status =
        cublasSetMathMode(handle, old_math_mode);
    TORCH_CHECK(gemm_status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS SGEMM failed");
    TORCH_CHECK(restore_status == CUBLAS_STATUS_SUCCESS,
                "failed to restore cuBLAS math mode");

    const int post_blocks =
        static_cast<int>((positions + threads - 1) / threads);
    post_kernel<<<post_blocks, threads, 0,
                  at::cuda::getCurrentCUDAStream()>>>(
        gemm_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        positions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_conv_ext = load_inline(
    name="inline_tf32_conv_post",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_post_cuda"],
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

        return _fused_conv_ext.fused_conv_post_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )
