import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

// Builds row-major [K, P] im2col data, where
// K = C * kernel_h * kernel_w and P = N * out_h * out_w.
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
    int64_t elements)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elements) {
        return;
    }

    const int64_t k = idx / positions;
    const int64_t p = idx % positions;

    const int64_t out_spatial = static_cast<int64_t>(out_h) * out_w;
    const int64_t n = p / out_spatial;
    const int64_t out_pos = p % out_spatial;
    const int out_y = static_cast<int>(out_pos / out_w);
    const int out_x = static_cast<int>(out_pos % out_w);

    const int kernel_area = kernel_h * kernel_w;
    const int c = static_cast<int>(k / kernel_area);
    const int kernel_pos = static_cast<int>(k % kernel_area);
    const int ky = kernel_pos / kernel_w;
    const int kx = kernel_pos % kernel_w;

    const int in_y = out_y * stride_h - pad_h + ky * dilation_h;
    const int in_x = out_x * stride_w - pad_w + kx * dilation_w;

    float value = 0.0f;
    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
        const int64_t input_idx =
            ((n * channels + c) * height + in_y) * width + in_x;
        value = input[input_idx];
    }
    columns[idx] = value;
}

// conv_output is laid out as row-major [out_channels, positions].
__global__ void fused_post_kernel(
    const float* __restrict__ conv_output,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total_positions)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    float minimum = conv_output[idx] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            conv_output[static_cast<int64_t>(c) * total_positions + idx]
            + bias[c];
        minimum = fminf(minimum, value);
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_conv_post_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "tensors must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected input/weight to be 4D and bias to be 1D");
    TORCH_CHECK(input.device() == weight.device() &&
                input.device() == bias.device(),
                "tensors must be on the same CUDA device");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(weight.size(1) == in_channels,
                "weight input channels must match input channels");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias size must match output channels");

    const int out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "invalid convolution output size");

    const int64_t spatial = static_cast<int64_t>(out_h) * out_w;
    const int64_t positions = static_cast<int64_t>(batch) * spatial;
    const int64_t reduction =
        static_cast<int64_t>(in_channels) * kernel_h * kernel_w;

    TORCH_CHECK(positions <= INT_MAX && reduction <= INT_MAX,
                "convolution dimensions exceed cuBLAS integer limits");

    auto columns = torch::empty({reduction, positions}, input.options());
    auto conv_output = torch::empty({out_channels, positions}, input.options());
    auto output = torch::empty({batch, 1, out_h, out_w}, input.options());

    constexpr int threads = 256;
    const int64_t column_elements = reduction * positions;
    const int column_blocks =
        static_cast<int>((column_elements + threads - 1) / threads);

    im2col_kernel<<<column_blocks, threads, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        columns.data_ptr<float>(),
        in_channels,
        height,
        width,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        positions,
        column_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");

    // Use ordinary FP32 math for this GEMM, then restore the shared handle's
    // previous mode.
    cublasMath_t previous_math_mode;
    TORCH_CHECK(cublasGetMathMode(handle, &previous_math_mode) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasGetMathMode failed");
    TORCH_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasSetMathMode failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t gemm_status = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(positions),
        out_channels,
        static_cast<int>(reduction),
        &alpha,
        columns.data_ptr<float>(),
        static_cast<int>(positions),
        weight.data_ptr<float>(),
        static_cast<int>(reduction),
        &beta,
        conv_output.data_ptr<float>(),
        static_cast<int>(positions));

    const cublasStatus_t restore_status =
        cublasSetMathMode(handle, previous_math_mode);
    TORCH_CHECK(gemm_status == CUBLAS_STATUS_SUCCESS, "cublasSgemm failed");
    TORCH_CHECK(restore_status == CUBLAS_STATUS_SUCCESS,
                "restoring cuBLAS math mode failed");

    const int post_blocks =
        static_cast<int>((positions + threads - 1) / threads);
    fused_post_kernel<<<post_blocks, threads, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        positions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_conv_ext = load_inline(
    name="fused_conv_im2col_sgemm_post",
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
        if self.conv.groups != 1:
            raise ValueError("This implementation supports groups=1 only")
        if self.conv.padding_mode != "zeros":
            raise ValueError("This implementation supports zero padding only")

        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return _fused_conv_ext.fused_conv_post_cuda(
            x.contiguous(),
            self.conv.weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )
