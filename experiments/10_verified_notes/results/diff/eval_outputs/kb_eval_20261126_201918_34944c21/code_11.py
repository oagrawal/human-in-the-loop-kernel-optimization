import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>

torch::Tensor conv2d_im2col_gemm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void im2col_kernel(
    const float* __restrict__ input,
    float* __restrict__ columns,
    int64_t batch,
    int64_t in_channels,
    int64_t height,
    int64_t width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t out_h,
    int64_t out_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t s0,
    int64_t s1,
    int64_t s2,
    int64_t s3,
    int64_t total_k,
    int64_t positions,
    int64_t total)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t p = idx % positions;
    const int64_t k = (idx / positions) % total_k;
    const int64_t b = idx / (positions * total_k);

    const int64_t ox = p % out_w;
    const int64_t oy = p / out_w;

    const int64_t kernel_area = kernel_h * kernel_w;
    const int64_t c = k / kernel_area;
    const int64_t r = (k / kernel_w) % kernel_h;
    const int64_t s = k % kernel_w;

    const int64_t iy = oy * stride_h - pad_h + r * dilation_h;
    const int64_t ix = ox * stride_w - pad_w + s * dilation_w;

    float value = 0.0f;
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
        value = input[b * s0 + c * s1 + iy * s2 + ix * s3];
    }

    // Row-major [K, positions], viewed by cuBLAS as column-major
    // [positions, K].
    columns[(b * total_k + k) * positions + p] = value;
}

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int64_t total_positions)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) return;

    const int64_t spatial_size = static_cast<int64_t>(height) * width;
    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base = batch_idx * channels * spatial_size + spatial_idx;

    float min_val = conv[base] + bias[0];
    bool has_nan = isnan(min_val);

    for (int c = 1; c < channels; ++c) {
        const float value =
            conv[base + static_cast<int64_t>(c) * spatial_size] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, value);
        }
    }

    if (has_nan) min_val = nanf("");
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor conv2d_im2col_gemm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(),
                "input and weight must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat,
                "input must be float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat,
                "weight must be float32");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4,
                "expected 4D tensors");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int64_t total_k = in_channels * kernel_h * kernel_w;
    const int64_t positions = out_h * out_w;
    const int64_t total_columns = batch * total_k * positions;

    auto columns = torch::empty({batch, total_k, positions}, input.options());
    auto output = torch::empty(
        {batch, out_channels, out_h, out_w}, input.options());

    if (total_columns > 0) {
        constexpr int threads = 256;
        const int blocks =
            static_cast<int>((total_columns + threads - 1) / threads);
        im2col_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            columns.data_ptr<float>(),
            batch,
            in_channels,
            height,
            width,
            kernel_h,
            kernel_w,
            out_h,
            out_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            input.stride(0),
            input.stride(1),
            input.stride(2),
            input.stride(3),
            total_k,
            positions,
            total_columns);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (batch > 0 && positions > 0) {
        cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

        cublasMath_t old_math_mode;
        TORCH_CHECK(
            cublasGetMathMode(handle, &old_math_mode) == CUBLAS_STATUS_SUCCESS,
            "cublasGetMathMode failed");
        TORCH_CHECK(
            cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH) ==
                CUBLAS_STATUS_SUCCESS,
            "cublasSetMathMode failed");

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // The row-major output is viewed as column-major [positions, out_channels].
        const cublasStatus_t status = cublasSgemmStridedBatched(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(positions),
            static_cast<int>(out_channels),
            static_cast<int>(total_k),
            &alpha,
            columns.data_ptr<float>(),
            static_cast<int>(positions),
            total_k * positions,
            weight.data_ptr<float>(),
            static_cast<int>(total_k),
            0,
            output.data_ptr<float>(),
            static_cast<int>(positions),
            out_channels * positions,
            static_cast<int>(batch));

        const cublasStatus_t restore_status =
            cublasSetMathMode(handle, old_math_mode);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                    "cublasSgemmStridedBatched failed");
        TORCH_CHECK(restore_status == CUBLAS_STATUS_SUCCESS,
                    "cublasSetMathMode restore failed");
    }

    return output;
}

torch::Tensor fused_min_tanh_cuda(
    torch::Tensor conv,
    torch::Tensor bias)
{
    c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int64_t total_positions =
        static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    if (total_positions > 0) {
        constexpr int threads = 256;
        const int blocks =
            static_cast<int>((total_positions + threads - 1) / threads);
        fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            height,
            width,
            total_positions);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_ext = load_inline(
    name="conv_im2col_gemm_fused_post",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["conv2d_im2col_gemm_cuda", "fused_min_tanh_cuda"],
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
        conv = _ext.conv2d_im2col_gemm_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _ext.fused_min_tanh_cuda(conv, self.conv.bias)
