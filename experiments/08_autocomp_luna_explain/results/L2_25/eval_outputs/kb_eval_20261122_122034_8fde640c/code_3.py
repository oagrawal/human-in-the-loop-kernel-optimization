import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_conv_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_cuda(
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


_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <climits>
#include <cstdint>

__global__ void im2col_split_kernel(
    const float* __restrict__ x,
    half* __restrict__ col_high,
    half* __restrict__ col_low,
    int64_t total,
    int64_t m_size,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_y,
    int64_t stride_x) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  // The im2col matrix is laid out as [K, M].
  const int64_t k = idx / m_size;
  const int64_t m = idx - k * m_size;

  const int64_t spatial = out_h * out_w;
  const int64_t n = m / spatial;
  const int64_t out_spatial = m - n * spatial;
  const int64_t oh = out_spatial / out_w;
  const int64_t ow = out_spatial - oh * out_w;

  const int64_t kw = k % kernel_w;
  const int64_t kh = (k / kernel_w) % kernel_h;
  const int64_t c = k / (kernel_h * kernel_w);

  const int64_t iy = oh * stride_h - pad_h + kh * dilation_h;
  const int64_t ix = ow * stride_w - pad_w + kw * dilation_w;

  float value = 0.0f;
  if (c < channels && iy >= 0 && iy < height && ix >= 0 && ix < width) {
    const int64_t offset =
        n * stride_n + c * stride_c + iy * stride_y + ix * stride_x;
    value = x[offset];
  }

  const half hi = __float2half_rn(value);
  col_high[idx] = hi;
  col_low[idx] = __float2half_rn(value - __half2float(hi));
}

__global__ void split_weight_kernel(
    const float* __restrict__ src,
    half* __restrict__ high,
    half* __restrict__ low,
    int64_t count) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;

  const float value = src[i];
  const half hi = __float2half_rn(value);
  high[i] = hi;
  low[i] = __float2half_rn(value - __half2float(hi));
}

__global__ void min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int channels) {
  const int64_t m =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= total) return;

  float minimum = __int_as_float(0x7f800000);
  bool found_nan = false;

  for (int c = 0; c < channels; ++c) {
    const float value = conv[m * channels + c] + bias[c];
    if (value != value) {
      if (!found_nan) {
        minimum = value;
        found_nan = true;
      }
    } else if (!found_nan && value < minimum) {
      minimum = value;
    }
  }

  output[m] = tanhf(tanhf(minimum));
}

static void check_gemm(cublasStatus_t status) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");
}

// The inputs are stored in row-major [O,K] and [K,M] layouts.
// cuBLAS sees them as column-major transposes, so both operands use OP_T.
static void gemm_half_accum_float(
    cublasHandle_t handle,
    const half* weight,
    const half* col,
    float* output,
    int out_channels,
    int m_size,
    int k_size,
    float beta) {
  const float alpha = 1.0f;
  check_gemm(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_T,
      out_channels,
      m_size,
      k_size,
      &alpha,
      weight,
      CUDA_R_16F,
      k_size,
      col,
      CUDA_R_16F,
      m_size,
      &beta,
      output,
      CUDA_R_32F,
      out_channels,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

torch::Tensor fused_conv_min_tanh_cuda(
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

  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
              "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kFloat &&
                  weight.scalar_type() == at::kFloat &&
                  bias.scalar_type() == at::kFloat,
              "this implementation expects float32 tensors");
  TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
              "expected NCHW input, OIHW weight, and 1D bias");

  const int64_t n = x.size(0);
  const int64_t in_channels = x.size(1);
  const int64_t height = x.size(2);
  const int64_t width = x.size(3);
  const int64_t out_channels = weight.size(0);
  const int64_t kernel_h = weight.size(2);
  const int64_t kernel_w = weight.size(3);

  TORCH_CHECK(weight.size(1) == in_channels,
              "this implementation expects groups=1");
  TORCH_CHECK(bias.size(0) == out_channels,
              "bias size must match output channels");

  const int64_t out_h =
      (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
  const int64_t out_w =
      (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
  TORCH_CHECK(out_h > 0 && out_w > 0, "invalid convolution output size");

  const int64_t m_size = n * out_h * out_w;
  const int64_t k_size = in_channels * kernel_h * kernel_w;
  const int64_t weight_count = out_channels * k_size;
  const int64_t col_count = k_size * m_size;

  TORCH_CHECK(m_size <= INT_MAX && k_size <= INT_MAX &&
                  out_channels <= INT_MAX,
              "convolution dimensions exceed cuBLAS integer limits");

  auto contiguous_weight = weight.contiguous();
  auto contiguous_bias = bias.contiguous();
  auto conv = at::empty({m_size, out_channels}, x.options());
  auto output = at::empty({n, 1, out_h, out_w}, x.options());

  auto weight_high = at::empty({weight_count}, x.options().dtype(at::kHalf));
  auto weight_low = at::empty({weight_count}, x.options().dtype(at::kHalf));
  auto col_high = at::empty({col_count}, x.options().dtype(at::kHalf));
  auto col_low = at::empty({col_count}, x.options().dtype(at::kHalf));

  constexpr int threads = 256;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  im2col_split_kernel<<<
      static_cast<unsigned int>((col_count + threads - 1) / threads),
      threads, 0, stream>>>(
      x.data_ptr<float>(),
      reinterpret_cast<half*>(col_high.data_ptr<at::Half>()),
      reinterpret_cast<half*>(col_low.data_ptr<at::Half>()),
      col_count,
      m_size,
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
      x.stride(0),
      x.stride(1),
      x.stride(2),
      x.stride(3));

  split_weight_kernel<<<
      static_cast<unsigned int>((weight_count + threads - 1) / threads),
      threads, 0, stream>>>(
      contiguous_weight.data_ptr<float>(),
      reinterpret_cast<half*>(weight_high.data_ptr<at::Half>()),
      reinterpret_cast<half*>(weight_low.data_ptr<at::Half>()),
      weight_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  float* conv_ptr = conv.data_ptr<float>();
  const auto* wh = reinterpret_cast<const half*>(
      weight_high.data_ptr<at::Half>());
  const auto* wl = reinterpret_cast<const half*>(
      weight_low.data_ptr<at::Half>());
  const auto* ch = reinterpret_cast<const half*>(
      col_high.data_ptr<at::Half>());
  const auto* cl = reinterpret_cast<const half*>(
      col_low.data_ptr<at::Half>());

  gemm_half_accum_float(
      handle, wh, ch, conv_ptr,
      static_cast<int>(out_channels), static_cast<int>(m_size),
      static_cast<int>(k_size), 0.0f);
  gemm_half_accum_float(
      handle, wh, cl, conv_ptr,
      static_cast<int>(out_channels), static_cast<int>(m_size),
      static_cast<int>(k_size), 1.0f);
  gemm_half_accum_float(
      handle, wl, ch, conv_ptr,
      static_cast<int>(out_channels), static_cast<int>(m_size),
      static_cast<int>(k_size), 1.0f);

  min_tanh_kernel<<<
      static_cast<unsigned int>((m_size + threads - 1) / threads),
      threads, 0, stream>>>(
      conv_ptr,
      contiguous_bias.data_ptr<float>(),
      output.data_ptr<float>(),
      m_size,
      static_cast<int>(out_channels));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""


_conv_extension = load_inline(
    name="inline_conv_im2col_tensorcore_min_tanh",
    cpp_sources=[_conv_cpp],
    cuda_sources=[_conv_cuda],
    functions=["fused_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """Convolution followed by channel-wise minimum and two tanh activations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        return _conv_extension.fused_conv_min_tanh_cuda(
            x,
            conv.weight,
            conv.bias,
            conv.stride[0],
            conv.stride[1],
            conv.padding[0],
            conv.padding[1],
            conv.dilation[0],
            conv.dilation[1],
        )
