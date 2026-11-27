import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv_post_cuda(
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
#include <ATen/cuda/CublasHandlePool.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

__global__ void split_weights_kernel(
    const float* __restrict__ weight,
    float* __restrict__ weight_hi,
    float* __restrict__ weight_lo,
    int64_t count)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const float value = weight[i];
    const float hi = __float_to_tf32(value);
    weight_hi[i] = hi;
    weight_lo[i] = isfinite(value) ? value - hi : 0.0f;
}

__global__ void im2col_split_kernel(
    const float* __restrict__ input,
    float* __restrict__ col_hi,
    float* __restrict__ col_lo,
    int64_t count,
    int64_t k_size,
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
    int dilation_w)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;

    // Row-major [M, K], viewed by cuBLAS as column-major [K, M].
    const int64_t m = i / k_size;
    const int64_t k = i - m * k_size;

    const int64_t spatial = static_cast<int64_t>(out_h) * out_w;
    const int64_t n = m / spatial;
    const int64_t out_pos = m - n * spatial;
    const int out_y = static_cast<int>(out_pos / out_w);
    const int out_x = static_cast<int>(out_pos - static_cast<int64_t>(out_y) * out_w);

    const int kernel_area = kernel_h * kernel_w;
    const int channel = static_cast<int>(k / kernel_area);
    const int kernel_pos = static_cast<int>(k - static_cast<int64_t>(channel) * kernel_area);
    const int kernel_y = kernel_pos / kernel_w;
    const int kernel_x = kernel_pos - kernel_y * kernel_w;

    const int in_y = out_y * stride_h - pad_h + kernel_y * dilation_h;
    const int in_x = out_x * stride_w - pad_w + kernel_x * dilation_w;

    float value = 0.0f;
    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
        const int64_t input_idx =
            ((n * channels + channel) * height + in_y) * width + in_x;
        value = input[input_idx];
    }

    const float hi = __float_to_tf32(value);
    col_hi[i] = hi;
    col_lo[i] = isfinite(value) ? value - hi : 0.0f;
}

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int channels,
    int64_t total)
{
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= total) return;

    float minimum = conv[m * channels] + bias[0];
    for (int c = 1; c < channels; ++c) {
        minimum = fminf(minimum, conv[m * channels + c] + bias[c]);
    }
    output[m] = tanhf(tanhf(minimum));
}

inline void check_cublas(cublasStatus_t status) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS call failed: ", static_cast<int>(status));
}

} // namespace


torch::Tensor conv_post_cuda(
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
    TORCH_CHECK(input.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "tensors must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1D bias");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    TORCH_CHECK(weight.size(1) == channels,
                "this implementation requires groups=1");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias size must match output channels");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0,
                "invalid convolution output dimensions");

    const int64_t m_size = batch * out_h * out_w;
    const int64_t k_size = static_cast<int64_t>(channels) * kernel_h * kernel_w;
    TORCH_CHECK(m_size <= INT_MAX && k_size <= INT_MAX && out_channels <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    const int64_t col_count = m_size * k_size;
    const int64_t weight_count = static_cast<int64_t>(out_channels) * k_size;
    TORCH_CHECK(col_count <= static_cast<int64_t>(INT_MAX) * kThreads &&
                weight_count <= static_cast<int64_t>(INT_MAX) * kThreads,
                "temporary matrix is too large");

    auto options = input.options();
    auto col_hi = torch::empty({m_size, k_size}, options);
    auto col_lo = torch::empty({m_size, k_size}, options);
    auto weight_hi = torch::empty({out_channels, k_size}, options);
    auto weight_lo = torch::empty({out_channels, k_size}, options);
    auto conv = torch::empty({m_size, out_channels}, options);
    auto output = torch::empty({batch, 1, out_h, out_w}, options);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int col_blocks = static_cast<int>((col_count + kThreads - 1) / kThreads);
    const int weight_blocks =
        static_cast<int>((weight_count + kThreads - 1) / kThreads);
    const int post_blocks = static_cast<int>((m_size + kThreads - 1) / kThreads);

    split_weights_kernel<<<weight_blocks, kThreads, 0, stream>>>(
        weight.data_ptr<float>(),
        weight_hi.data_ptr<float>(),
        weight_lo.data_ptr<float>(),
        weight_count);

    im2col_split_kernel<<<col_blocks, kThreads, 0, stream>>>(
        input.data_ptr<float>(),
        col_hi.data_ptr<float>(),
        col_lo.data_ptr<float>(),
        col_count,
        k_size,
        channels,
        height,
        width,
        static_cast<int>(out_h),
        static_cast<int>(out_w),
        kernel_h,
        kernel_w,
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(dilation_h),
        static_cast<int>(dilation_w));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    check_cublas(cublasSetStream(handle, stream));
    check_cublas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));

    const float alpha = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one = 1.0f;
    const auto compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    const auto algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    // C = weight * im2col, with row-major matrices represented as
    // column-major transposes for cuBLAS. C is stored row-major [M, O].
    check_cublas(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out_channels, static_cast<int>(m_size), static_cast<int>(k_size),
        &alpha,
        weight_hi.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        col_hi.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        &beta_zero,
        conv.data_ptr<float>(), CUDA_R_32F, out_channels,
        compute_type, algo));

    // Accumulate the two cross terms. The low-by-low term is omitted.
    check_cublas(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out_channels, static_cast<int>(m_size), static_cast<int>(k_size),
        &alpha,
        weight_lo.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        col_hi.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        &beta_one,
        conv.data_ptr<float>(), CUDA_R_32F, out_channels,
        compute_type, algo));

    check_cublas(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out_channels, static_cast<int>(m_size), static_cast<int>(k_size),
        &alpha,
        weight_hi.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        col_lo.data_ptr<float>(), CUDA_R_32F, static_cast<int>(k_size),
        &beta_one,
        conv.data_ptr<float>(), CUDA_R_32F, out_channels,
        compute_type, algo));

    fused_post_nhwc_kernel<<<post_blocks, kThreads, 0, stream>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        m_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""


_fused_conv_ext = load_inline(
    name="inline_tf32x3_conv_post",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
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
        return _fused_conv_ext.conv_post_cuda(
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
