import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_conv_postprocess_cpp = r"""
#include <torch/extension.h>

torch::Tensor conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias);
"""


_conv_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CublasHandlePool.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int reduction_size,
    int spatial_size) {
    const int batch = blockIdx.y;
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total =
        static_cast<int64_t>(reduction_size) * spatial_size;
    if (index >= total) {
        return;
    }

    const int reduction_index = static_cast<int>(index / spatial_size);
    const int spatial_index = static_cast<int>(index % spatial_size);

    const int out_y = spatial_index / out_w;
    const int out_x = spatial_index % out_w;
    const int channel = reduction_index / (kernel_h * kernel_w);
    const int kernel_y = (reduction_index / kernel_w) % kernel_h;
    const int kernel_x = reduction_index % kernel_w;

    const int in_y = out_y * stride_h - pad_h + kernel_y * dilation_h;
    const int in_x = out_x * stride_w - pad_w + kernel_x * dilation_w;

    const int64_t column_offset =
        (static_cast<int64_t>(batch) * reduction_size + reduction_index) *
            spatial_size +
        spatial_index;

    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
        const int64_t input_offset =
            ((static_cast<int64_t>(batch) * channels + channel) * height +
             in_y) *
                width +
            in_x;
        columns[column_offset] = x[input_offset];
    } else {
        columns[column_offset] = 0.0f;
    }
}

torch::Tensor conv_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "x and weight must be 4D tensors");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                    dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));

    const int out_channels = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == channels,
                "weight input channels must match x");
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int64_t out_h_64 =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w_64 =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h_64 > 0 && out_w_64 > 0,
                "convolution output dimensions must be positive");

    const int out_h = static_cast<int>(out_h_64);
    const int out_w = static_cast<int>(out_w_64);
    const int spatial_size = out_h * out_w;
    const int reduction_size = channels * kernel_h * kernel_w;

    auto columns = torch::empty(
        {batch, reduction_size, spatial_size}, x.options());
    auto output = torch::empty(
        {batch, out_channels, out_h, out_w}, x.options());

    constexpr int threads = 256;
    const int64_t columns_per_batch =
        static_cast<int64_t>(reduction_size) * spatial_size;
    const dim3 im2col_grid(
        static_cast<unsigned int>((columns_per_batch + threads - 1) / threads),
        batch);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    im2col_kernel<<<im2col_grid, threads, 0, stream>>>(
        x.data_ptr<float>(),
        columns.data_ptr<float>(),
        channels,
        height,
        width,
        kernel_h,
        kernel_w,
        out_h,
        out_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        reduction_size,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Interpret columns as column-major [spatial_size, reduction_size],
    // weights as column-major [reduction_size, out_channels], and output as
    // column-major [spatial_size, out_channels].
    const int m = spatial_size;
    const int n = out_channels;
    const int k = reduction_size;
    const int lda = spatial_size;
    const int ldb = reduction_size;
    const int ldc = spatial_size;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");
    TORCH_CHECK(
        cublasGemmStridedBatchedEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            m,
            n,
            k,
            &alpha,
            columns.data_ptr<float>(),
            CUDA_R_32F,
            lda,
            static_cast<long long>(reduction_size) * spatial_size,
            weight.data_ptr<float>(),
            CUDA_R_32F,
            ldb,
            0,
            &beta,
            output.data_ptr<float>(),
            CUDA_R_32F,
            ldc,
            static_cast<long long>(out_channels) * spatial_size,
            batch,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
        "cublasGemmStridedBatchedEx failed");

    return output;
}

__global__ void reduce_bias_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int spatial) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (p >= spatial) {
        return;
    }

    const int64_t base = (static_cast<int64_t>(n) * channels) * spatial + p;
    float minimum = conv[base] + bias[0];

    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value =
            conv[base + static_cast<int64_t>(c) * spatial] + bias[c];
        if (value < minimum) {
            minimum = value;
        }
    }

    out[static_cast<int64_t>(n) * spatial + p] = tanhf(tanhf(minimum));
}

torch::Tensor postprocess_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32,
                "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "bias must be float32");
    TORCH_CHECK(conv.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv.device());

    const int n = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int spatial = height * width;
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channels");

    auto out = torch::empty({n, 1, height, width}, conv.options());
    constexpr int threads = 256;
    const dim3 blocks((spatial + threads - 1) / threads, n);

    reduce_bias_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_conv_postprocess_module = load_inline(
    name="conv_im2col_tf32_postprocess",
    cpp_sources=_conv_postprocess_cpp,
    cuda_sources=_conv_postprocess_cuda,
    functions=["conv_cuda", "postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Convolution followed by a channel-wise minimum and two tanh operations.
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = _conv_postprocess_module.conv_cuda(
            x,
            self.conv.weight,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
        return _conv_postprocess_module.postprocess_cuda(
            conv_out, self.conv.bias
        )
