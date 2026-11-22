import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <cstdint>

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
                "expected x[N,C,H,W], weight[O,C,KH,KW], and bias[O]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(weight.size(1) == x.size(1) &&
                bias.size(0) == weight.size(0),
                "incompatible channel dimensions");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    return conv_bias_min_tanh_cuda(
        x, weight, bias, stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <climits>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t total,
    int64_t positions,
    int64_t input_h,
    int64_t input_w,
    int64_t output_h,
    int64_t output_w,
    int channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w)
{
    const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= total) return;

    const int64_t k = q / positions;
    const int64_t p = q - k * positions;
    const int64_t spatial = output_h * output_w;
    const int64_t n = p / spatial;
    const int64_t s = p - n * spatial;
    const int64_t oh = s / output_w;
    const int64_t ow = s - oh * output_w;

    const int64_t kernel_area = static_cast<int64_t>(kernel_h) * kernel_w;
    const int c = static_cast<int>(k / kernel_area);
    const int64_t rem = k - static_cast<int64_t>(c) * kernel_area;
    const int kh = static_cast<int>(rem / kernel_w);
    const int kw = static_cast<int>(rem - static_cast<int64_t>(kh) * kernel_w);

    const int64_t ih =
        oh * stride_h - pad_h + static_cast<int64_t>(kh) * dilation_h;
    const int64_t iw =
        ow * stride_w - pad_w + static_cast<int64_t>(kw) * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < input_h && iw >= 0 && iw < input_w) {
        const int64_t input_index =
            ((n * channels + c) * input_h + ih) * input_w + iw;
        value = x[input_index];
    }

    // Row-major [K, positions], interpreted by cuBLAS as column-major
    // [positions, K].
    col[k * positions + p] = value;
}

__global__ void reduce_bias_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t positions,
    int channels)
{
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= positions) return;

    float minimum = conv[p] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value = conv[static_cast<int64_t>(c) * positions + p] + bias[c];
        if (isnan(value)) {
            minimum = value;
            break;
        }
        if (value < minimum) minimum = value;
    }

    out[p] = tanhf(tanhf(minimum));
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
    int64_t dilation_w)
{
    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t input_h = x.size(2);
    const int64_t input_w = x.size(3);

    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int64_t output_h =
        (input_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t output_w =
        (input_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    TORCH_CHECK(output_h > 0 && output_w > 0,
                "convolution output must be non-empty");

    const int64_t positions = n * output_h * output_w;
    const int64_t k_size = static_cast<int64_t>(channels) * kernel_h * kernel_w;
    TORCH_CHECK(positions <= INT_MAX && k_size <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    auto out = torch::empty({n, 1, output_h, output_w}, x.options());
    if (positions == 0) return out;

    auto col = torch::empty({k_size, positions}, x.options());
    auto conv = torch::empty({out_channels, positions}, x.options());

    constexpr int threads = 256;
    const int64_t col_elements = k_size * positions;
    const int col_blocks = static_cast<int>((col_elements + threads - 1) / threads);

    im2col_kernel<<<col_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        col.data_ptr<float>(),
        col_elements,
        positions,
        input_h,
        input_w,
        output_h,
        output_w,
        channels,
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        at::cuda::getCurrentCUDABlasHandle(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(positions),
        out_channels,
        static_cast<int>(k_size),
        &alpha,
        col.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(positions),
        weight.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(k_size),
        &beta,
        conv.data_ptr<float>(),
        CUDA_R_32F,
        static_cast<int>(positions),
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS convolution GEMM failed");

    const int reduce_blocks =
        static_cast<int>((positions + threads - 1) / threads);
    reduce_bias_min_tanh_kernel<<<reduce_blocks, threads, 0,
                                  at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        positions,
        out_channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_ops = load_inline(
    name="inline_conv_bias_min_double_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_bias_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


def _pair(value):
    if isinstance(value, tuple):
        return value
    return (value, value)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        stride_h, stride_w = _pair(self.conv.stride)
        pad_h, pad_w = _pair(self.conv.padding)
        dilation_h, dilation_w = _pair(self.conv.dilation)

        return _fused_ops.conv_bias_min_tanh(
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
