import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor conv_im2col_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);

torch::Tensor postprocess_cuda(torch::Tensor conv_out, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void im2col_kernel(
    const float* __restrict__ input,
    float* __restrict__ col,
    int batch,
    int channels,
    int height,
    int width,
    int groups,
    int channels_per_group,
    int kernel_h,
    int kernel_w,
    int output_h,
    int output_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int spatial_size,
    int k_per_group,
    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int spatial_idx = idx % spatial_size;
    int k_idx = (idx / spatial_size) % k_per_group;
    int group_idx = (idx / (spatial_size * k_per_group)) % groups;
    int batch_idx = idx / (spatial_size * k_per_group * groups);

    int kernel_area = kernel_h * kernel_w;
    int channel_local = k_idx / kernel_area;
    int kernel_idx = k_idx % kernel_area;
    int kernel_y = kernel_idx / kernel_w;
    int kernel_x = kernel_idx % kernel_w;

    int output_y = spatial_idx / output_w;
    int output_x = spatial_idx % output_w;
    int input_y = output_y * stride_h - pad_h + kernel_y * dilation_h;
    int input_x = output_x * stride_w - pad_w + kernel_x * dilation_w;

    float value = 0.0f;
    if (input_y >= 0 && input_y < height && input_x >= 0 && input_x < width) {
        int channel = group_idx * channels_per_group + channel_local;
        int input_offset =
            ((batch_idx * channels + channel) * height + input_y) * width + input_x;
        value = input[input_offset];
    }

    // Contiguous layout: [batch, groups, K, spatial].
    col[idx] = value;
}

__global__ void postprocess_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int total,
    int channels,
    int spatial_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int batch_idx = idx / spatial_size;
    int spatial_idx = idx - batch_idx * spatial_size;
    int base = batch_idx * channels * spatial_size + spatial_idx;

    float min_val = conv_out[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        float val = conv_out[base + c * spatial_size] + bias[c];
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

torch::Tensor conv_im2col_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                "input and weight must be contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int output_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int group_count = static_cast<int>(groups);

    TORCH_CHECK(group_count > 0 && channels % group_count == 0 &&
                    output_channels % group_count == 0,
                "invalid group count");

    const int output_h =
        (height + 2 * static_cast<int>(pad_h) -
         static_cast<int>(dilation_h) * (kernel_h - 1) - 1) /
            static_cast<int>(stride_h) +
        1;
    const int output_w =
        (width + 2 * static_cast<int>(pad_w) -
         static_cast<int>(dilation_w) * (kernel_w - 1) - 1) /
            static_cast<int>(stride_w) +
        1;
    TORCH_CHECK(output_h > 0 && output_w > 0, "invalid convolution output size");

    const int spatial_size = output_h * output_w;
    const int channels_per_group = channels / group_count;
    const int outputs_per_group = output_channels / group_count;
    const int k_per_group = channels_per_group * kernel_h * kernel_w;
    const int col_total = batch * group_count * k_per_group * spatial_size;

    auto col = torch::empty({batch, group_count, k_per_group, spatial_size},
                            input.options());
    auto output = torch::empty({batch, output_channels, output_h, output_w},
                               input.options());

    constexpr int threads = 256;
    const int blocks = (col_total + threads - 1) / threads;
    im2col_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        col.data_ptr<float>(),
        batch,
        channels,
        height,
        width,
        group_count,
        channels_per_group,
        kernel_h,
        kernel_w,
        output_h,
        output_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w),
        spatial_size,
        k_per_group,
        col_total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const long long stride_a =
        static_cast<long long>(group_count) * k_per_group * spatial_size;
    const long long stride_c =
        static_cast<long long>(output_channels) * spatial_size;

    // col is [K, spatial] in row-major memory, equivalent to [spatial, K]
    // column-major. We compute [spatial, K] * [K, outputs_per_group].
    for (int g = 0; g < group_count; ++g) {
        const float* a = col.data_ptr<float>() +
                         static_cast<long long>(g) * k_per_group * spatial_size;
        const float* b = weight.data_ptr<float>() +
                         static_cast<long long>(g) * outputs_per_group * k_per_group;
        float* c = output.data_ptr<float>() +
                   static_cast<long long>(g) * outputs_per_group * spatial_size;

        cublasStatus_t status = cublasGemmStridedBatchedEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            spatial_size,
            outputs_per_group,
            k_per_group,
            &alpha,
            a,
            CUDA_R_32F,
            spatial_size,
            stride_a,
            b,
            CUDA_R_32F,
            k_per_group,
            0,
            &beta,
            c,
            CUDA_R_32F,
            spatial_size,
            stride_c,
            batch,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                    "cuBLAS convolution GEMM failed");
    }

    return output;
}

torch::Tensor postprocess_cuda(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int batch = static_cast<int>(conv_out.size(0));
    const int channels = static_cast<int>(conv_out.size(1));
    const int height = static_cast<int>(conv_out.size(2));
    const int width = static_cast<int>(conv_out.size(3));
    const int spatial_size = height * width;
    const int total = batch * spatial_size;

    auto out = torch::empty({batch, 1, height, width}, conv_out.options());

    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    postprocess_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_conv_extension = load_inline(
    name="conv_im2col_tf32_and_postprocess",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_im2col_cuda", "postprocess_cuda"],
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
        x = x.contiguous()

        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        conv_out = _conv_extension.conv_im2col_cuda(
            x,
            self.conv.weight,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
        return _conv_extension.postprocess_cuda(conv_out, self.conv.bias)
