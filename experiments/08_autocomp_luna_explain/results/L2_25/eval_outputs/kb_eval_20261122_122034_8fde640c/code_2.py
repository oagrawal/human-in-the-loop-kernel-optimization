import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh_cuda(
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

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDABlas.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

__global__ void im2col_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int64_t count,
    int64_t m_size,
    int channels,
    int height,
    int width,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w,
    int conv_stride_h,
    int conv_stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;

  // col is row-major [K, M], where K = C * KH * KW and M = N * OH * OW.
  const int64_t k = idx / m_size;
  const int64_t m = idx - k * m_size;

  const int64_t pixels_per_image = static_cast<int64_t>(out_h) * out_w;
  const int64_t n = m / pixels_per_image;
  const int64_t spatial = m - n * pixels_per_image;
  const int oh = static_cast<int>(spatial / out_w);
  const int ow = static_cast<int>(spatial - static_cast<int64_t>(oh) * out_w);

  const int kernel_area = kernel_h * kernel_w;
  const int c = static_cast<int>(k / kernel_area);
  const int rem = static_cast<int>(k - static_cast<int64_t>(c) * kernel_area);
  const int kh = rem / kernel_w;
  const int kw = rem - kh * kernel_w;

  const int ih = oh * conv_stride_h - pad_h + kh * dilation_h;
  const int iw = ow * conv_stride_w - pad_w + kw * dilation_w;

  float value = 0.0f;
  if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
    const int64_t offset =
        n * stride_n + static_cast<int64_t>(c) * stride_c +
        static_cast<int64_t>(ih) * stride_h +
        static_cast<int64_t>(iw) * stride_w;
    value = x[offset];
  }
  col[idx] = value;
}

__global__ void min_double_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int channels) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  float minimum = CUDART_INF_F;
  bool found_nan = false;

  for (int c = 0; c < channels; ++c) {
    const float value = raw[static_cast<int64_t>(c) * total + idx] + bias[c];
    if (value != value) {
      if (!found_nan) {
        minimum = value;
        found_nan = true;
      }
    } else if (!found_nan && value < minimum) {
      minimum = value;
    }
  }

  output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int channels = static_cast<int>(x.size(1));
  const int height = static_cast<int>(x.size(2));
  const int width = static_cast<int>(x.size(3));
  const int out_channels = static_cast<int>(weight.size(0));
  const int kernel_h = static_cast<int>(weight.size(2));
  const int kernel_w = static_cast<int>(weight.size(3));

  const int out_h =
      (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
  const int out_w =
      (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
  const int64_t m_size = n * out_h * out_w;
  const int64_t k_size =
      static_cast<int64_t>(channels) * kernel_h * kernel_w;
  const int64_t col_count = k_size * m_size;

  TORCH_CHECK(
      m_size <= INT_MAX && k_size <= INT_MAX,
      "Convolution dimensions exceed cuBLAS integer limits");

  auto output = torch::empty({n, 1, out_h, out_w}, x.options());
  if (m_size == 0) return output;

  auto w = weight.contiguous();
  auto col = torch::empty({k_size, m_size}, x.options());
  auto raw = torch::empty({out_channels, m_size}, x.options());

  constexpr int threads = 256;
  const int col_blocks =
      static_cast<int>((col_count + threads - 1) / threads);

  im2col_kernel<<<col_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(),
      col.data_ptr<float>(),
      col_count,
      m_size,
      channels,
      height,
      width,
      out_h,
      out_w,
      kernel_h,
      kernel_w,
      x.stride(0),
      x.stride(1),
      x.stride(2),
      x.stride(3),
      static_cast<int>(stride_h),
      static_cast<int>(stride_w),
      static_cast<int>(pad_h),
      static_cast<int>(pad_w),
      static_cast<int>(dilation_h),
      static_cast<int>(dilation_w));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Interpret row-major [K, M] as column-major [M, K], and row-major
  // weights [O, K] as column-major [K, O].
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status = cublasGemmEx(
      at::cuda::getCurrentCUDABlasHandle(),
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      static_cast<int>(m_size),
      out_channels,
      static_cast<int>(k_size),
      &alpha,
      col.data_ptr<float>(),
      CUDA_R_32F,
      static_cast<int>(m_size),
      w.data_ptr<float>(),
      CUDA_R_32F,
      static_cast<int>(k_size),
      &beta,
      raw.data_ptr<float>(),
      CUDA_R_32F,
      static_cast<int>(m_size),
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");

  const int out_blocks = static_cast<int>((m_size + threads - 1) / threads);
  min_double_tanh_kernel<<<out_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      raw.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      m_size,
      out_channels);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""

_ext = load_inline(
    name="tf32_im2col_conv_min_tanh",
    cpp_sources=[_cpp_src],
    cuda_sources=[_cuda_src],
    functions=["conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas"],
    verbose=False,
)


class ModelNew(nn.Module):
    """Convolution followed by channel-wise minimum and two tanh activations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _ext.conv_min_tanh_cuda(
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
