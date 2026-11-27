import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor conv2d_tf32(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);

torch::Tensor fused_min_tanh_nhwc(
    torch::Tensor y,
    torch::Tensor bias,
    int64_t n,
    int64_t h,
    int64_t w);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv2d_tf32", &conv2d_tf32);
    m.def("fused_min_tanh_nhwc", &fused_min_tanh_nhwc);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <float.h>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int n_batch,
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
    int k_size,
    int64_t total)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    // Linear storage is [M, K], equivalent to column-major [K, M].
    const int64_t m = idx / k_size;
    const int k = static_cast<int>(idx - m * k_size);

    const int kw = k % kernel_w;
    const int kh = (k / kernel_w) % kernel_h;
    const int c = k / (kernel_h * kernel_w);

    const int ow = static_cast<int>(m % out_w);
    const int oh = static_cast<int>((m / out_w) % out_h);
    const int n = static_cast<int>(m / (static_cast<int64_t>(out_h) * out_w));

    const int ih = oh * stride_h - pad_h + kh * dilation_h;
    const int iw = ow * stride_w - pad_w + kw * dilation_w;

    float value = 0.0f;
    if (n < n_batch && c < channels &&
        ih >= 0 && ih < height && iw >= 0 && iw < width) {
        const int64_t offset =
            ((static_cast<int64_t>(n) * channels + c) * height + ih) * width + iw;
        value = x[offset];
    }
    col[idx] = value;
}

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t total_positions)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 4 + warp;

    if (p >= total_positions) {
        return;
    }

    float v = FLT_MAX;
    for (int c = lane; c < channels; c += 32) {
        v = fminf(v, y[p * channels + c] + bias[c]);
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(mask, v, offset));
    }

    if (lane == 0) {
        out[p] = tanhf(tanhf(v));
    }
}

torch::Tensor conv2d_tf32(
    torch::Tensor x,
    torch::Tensor weight,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.device() == weight.device(), "inputs must be on the same device");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4,
                "x and weight must be 4D tensors");
    TORCH_CHECK(x.size(1) == weight.size(1), "channel mismatch");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0, "invalid convolution parameters");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));

    const int out_h = static_cast<int>(
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1);
    const int out_w = static_cast<int>(
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1);
    TORCH_CHECK(out_h > 0 && out_w > 0, "convolution output dimensions must be positive");

    const int k_size = channels * kernel_h * kernel_w;
    const int64_t m_size = static_cast<int64_t>(n) * out_h * out_w;

    auto col = torch::empty({m_size, k_size}, x.options());
    auto y = torch::empty({m_size, out_channels}, x.options());

    constexpr int threads = 256;
    const int64_t im2col_total = m_size * k_size;
    const int blocks = static_cast<int>((im2col_total + threads - 1) / threads);
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    if (im2col_total > 0) {
        im2col_kernel<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(),
            col.data_ptr<float>(),
            n, channels, height, width, out_h, out_w, kernel_h, kernel_w,
            static_cast<int>(stride_h), static_cast<int>(stride_w),
            static_cast<int>(pad_h), static_cast<int>(pad_w),
            static_cast<int>(dilation_h), static_cast<int>(dilation_w),
            k_size, im2col_total);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Weight storage [out_channels, K] is column-major [K, out_channels].
    // The GEMM produces column-major [out_channels, M], stored as [M, out_channels].
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS,
                "cublasSetStream failed");
    TORCH_CHECK(
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS,
        "cublasSetPointerMode failed");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        out_channels,
        static_cast<int>(m_size),
        k_size,
        &alpha,
        weight.data_ptr<float>(),
        CUDA_R_32F,
        k_size,
        col.data_ptr<float>(),
        CUDA_R_32F,
        k_size,
        &beta,
        y.data_ptr<float>(),
        CUDA_R_32F,
        out_channels,
        CUBLAS_COMPUTE_32F_FAST_TF32,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                "cuBLAS convolution GEMM failed");

    return y;
}

torch::Tensor fused_min_tanh_nhwc(
    torch::Tensor y,
    torch::Tensor bias,
    int64_t n,
    int64_t h,
    int64_t w)
{
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(y.is_contiguous() && bias.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(y.device() == bias.device(), "inputs must be on the same device");
    TORCH_CHECK(y.dim() == 2 && bias.dim() == 1,
                "unexpected convolution output or bias dimensions");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int channels = static_cast<int>(y.size(1));
    const int64_t total = n * h * w;
    TORCH_CHECK(y.size(0) == total, "unexpected convolution output size");
    TORCH_CHECK(bias.numel() == channels, "bias size does not match channels");

    auto out = torch::empty({n, 1, h, w}, y.options());

    constexpr int threads = 128;
    const int blocks = static_cast<int>((total + 3) / 4);
    if (total > 0) {
        min_tanh_nhwc_kernel<<<
            blocks, threads, 0,
            at::cuda::getCurrentCUDAStream(y.get_device()).stream()>>>(
            y.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            total);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_tf32_im2col_conv",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_ldflags=["-lcublas"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._extension = _get_extension()

    def forward(self, x):
        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        y = self._extension.conv2d_tf32(
            x,
            self.conv.weight,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        )

        n = x.size(0)
        out_h = (
            x.size(2)
            + 2 * pad_h
            - dilation_h * (self.conv.kernel_size[0] - 1)
            - 1
        ) // stride_h + 1
        out_w = (
            x.size(3)
            + 2 * pad_w
            - dilation_w * (self.conv.kernel_size[1] - 1)
            - 1
        ) // stride_w + 1

        return self._extension.fused_min_tanh_nhwc(
            y, self.conv.bias, n, out_h, out_w
        )
