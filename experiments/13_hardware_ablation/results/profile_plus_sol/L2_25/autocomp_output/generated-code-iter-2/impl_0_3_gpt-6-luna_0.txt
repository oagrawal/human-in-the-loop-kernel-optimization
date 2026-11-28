import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDABlas.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cmath>
#include <cstdint>

__global__ void im2col_split_kernel(
    const float* __restrict__ x,
    float* __restrict__ col_hi,
    float* __restrict__ col_lo,
    int64_t total,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t reduction_size,
    int64_t spatial_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t spatial_idx = idx % spatial_size;
    const int64_t k = (idx / spatial_size) % reduction_size;
    const int64_t n = idx / (spatial_size * reduction_size);

    const int64_t kernel_plane = kernel_h * kernel_w;
    const int64_t c = k / kernel_plane;
    const int64_t kernel_idx = k % kernel_plane;
    const int64_t kh = kernel_idx / kernel_w;
    const int64_t kw = kernel_idx % kernel_w;

    const int64_t oh = spatial_idx / out_w;
    const int64_t ow = spatial_idx % out_w;
    const int64_t ih = oh * stride_h - pad_h + kh * dilation_h;
    const int64_t iw = ow * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
        const int64_t input_idx =
            ((n * channels + c) * height + ih) * width + iw;
        value = x[input_idx];
    }

    const float hi = __float_to_tf32(value);
    col_hi[idx] = hi;
    col_lo[idx] = value - hi;
}

__global__ void split_weight_kernel(
    const float* __restrict__ weight,
    float* __restrict__ weight_hi,
    float* __restrict__ weight_lo,
    int64_t total) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const float value = weight[idx];
    const float hi = __float_to_tf32(value);
    weight_hi[idx] = hi;
    weight_lo[idx] = value - hi;
}

__global__ void fused_post_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int64_t spatial_size) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int64_t n = idx / spatial_size;
    const int64_t spatial_idx = idx - n * spatial_size;
    const int64_t base = n * channels * spatial_size + spatial_idx;

    float min_value = conv[base] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
        const float value = conv[base + c * spatial_size] + bias[c];
        if (value < min_value || isnan(value)) {
            min_value = value;
        }
    }

    out[idx] = tanhf(tanhf(min_value));
}

torch::Tensor fused_conv_post(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "x, weight, and bias must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "x, weight, and bias must be float32");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected x [N,C,H,W], weight [O,C,KH,KW], bias [O]");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                bias.is_contiguous(),
                "x, weight, and bias must be contiguous");
    TORCH_CHECK(groups == 1, "this implementation requires groups=1");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int64_t in_channels = x.size(1);
    const int64_t height = x.size(2);
    const int64_t width = x.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(weight.size(1) == in_channels,
                "weight input channels must match x");
    TORCH_CHECK(bias.size(0) == out_channels,
                "bias size must match output channels");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");
    TORCH_CHECK(out_channels > 0, "out_channels must be positive");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    TORCH_CHECK(out_h > 0 && out_w > 0, "invalid convolution output shape");

    const int64_t spatial_size = out_h * out_w;
    const int64_t reduction_size = in_channels * kernel_h * kernel_w;
    const int64_t col_size = n * reduction_size * spatial_size;
    const int64_t weight_size = out_channels * reduction_size;

    TORCH_CHECK(spatial_size <= INT_MAX && out_channels <= INT_MAX &&
                reduction_size <= INT_MAX && n <= INT_MAX,
                "convolution dimensions exceed cuBLAS limits");

    auto out = torch::empty({n, 1, out_h, out_w}, x.options());
    if (n == 0) {
        return out;
    }

    auto col_hi = torch::empty({col_size}, x.options());
    auto col_lo = torch::empty({col_size}, x.options());
    auto weight_hi = torch::empty({weight_size}, weight.options());
    auto weight_lo = torch::empty({weight_size}, weight.options());
    auto conv = torch::empty({n, out_channels, spatial_size}, x.options());

    constexpr int threads = 256;
    const int col_blocks = static_cast<int>((col_size + threads - 1) / threads);
    const int weight_blocks =
        static_cast<int>((weight_size + threads - 1) / threads);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    im2col_split_kernel<<<col_blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        col_hi.data_ptr<float>(),
        col_lo.data_ptr<float>(),
        col_size,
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
        reduction_size,
        spatial_size);

    split_weight_kernel<<<weight_blocks, threads, 0, stream>>>(
        weight.data_ptr<float>(),
        weight_hi.data_ptr<float>(),
        weight_lo.data_ptr<float>(),
        weight_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");
    TORCH_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasSetPointerMode failed");

    const int m = static_cast<int>(spatial_size);
    const int nn = static_cast<int>(out_channels);
    const int k = static_cast<int>(reduction_size);
    const int batch_count = static_cast<int>(n);
    const long long stride_a =
        static_cast<long long>(reduction_size) * spatial_size;
    const long long stride_b = 0;
    const long long stride_c =
        static_cast<long long>(out_channels) * spatial_size;

    const float alpha = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one = 1.0f;
    float* conv_ptr = conv.data_ptr<float>();

    auto run_gemm = [&](const float* a, const float* b, const float* beta) {
        return cublasGemmStridedBatchedEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            m,
            nn,
            k,
            &alpha,
            a,
            CUDA_R_32F,
            m,
            stride_a,
            b,
            CUDA_R_32F,
            k,
            stride_b,
            beta,
            conv_ptr,
            CUDA_R_32F,
            m,
            stride_c,
            batch_count,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT);
    };

    TORCH_CHECK(run_gemm(col_hi.data_ptr<float>(),
                         weight_hi.data_ptr<float>(),
                         &beta_zero) == CUBLAS_STATUS_SUCCESS,
                "first cuBLAS GEMM failed");
    TORCH_CHECK(run_gemm(col_lo.data_ptr<float>(),
                         weight_hi.data_ptr<float>(),
                         &beta_one) == CUBLAS_STATUS_SUCCESS,
                "second cuBLAS GEMM failed");
    TORCH_CHECK(run_gemm(col_hi.data_ptr<float>(),
                         weight_lo.data_ptr<float>(),
                         &beta_one) == CUBLAS_STATUS_SUCCESS,
                "third cuBLAS GEMM failed");

    const int64_t total = n * spatial_size;
    const int post_blocks = static_cast<int>((total + threads - 1) / threads);
    fused_post_kernel<<<post_blocks, threads, 0, stream>>>(
        conv_ptr,
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        out_channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="inline_tf32x3_conv_post_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_conv_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublas"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        return _get_fused_extension().fused_conv_post(
            x,
            conv.weight,
            conv.bias,
            conv.stride[0],
            conv.stride[1],
            conv.padding[0],
            conv.padding[1],
            conv.dilation[0],
            conv.dilation[1],
            conv.groups,
        )
