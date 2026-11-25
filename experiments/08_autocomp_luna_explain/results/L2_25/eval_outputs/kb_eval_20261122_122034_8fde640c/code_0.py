import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_conv_cpp = r"""
#include <torch/extension.h>

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

__global__ void im2col_kernel(
    const float* __restrict__ input,
    float* __restrict__ columns,
    int64_t total,
    int channels,
    int out_height,
    int out_width,
    int kernel_height,
    int kernel_width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int kernel_area = kernel_height * kernel_width;
  const int k_size = channels * kernel_area;
  const int64_t m = idx / k_size;
  const int k = static_cast<int>(idx - m * k_size);

  const int64_t spatial = m % (static_cast<int64_t>(out_height) * out_width);
  const int64_t n = m / (static_cast<int64_t>(out_height) * out_width);
  const int oh = static_cast<int>(spatial / out_width);
  const int ow = static_cast<int>(spatial - static_cast<int64_t>(oh) * out_width);

  const int c = k / kernel_area;
  const int kernel_pos = k - c * kernel_area;
  const int kh = kernel_pos / kernel_width;
  const int kw = kernel_pos - kh * kernel_width;

  const int64_t input_offset =
      n * stride_n + c * stride_c +
      static_cast<int64_t>(oh + kh) * stride_h +
      static_cast<int64_t>(ow + kw) * stride_w;

  columns[idx] = input[input_offset];
}

__global__ void min_tanh_kernel(
    const float* __restrict__ gemm_output,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t positions,
    int channels) {
  const int64_t m =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= positions) return;

  float minimum = __int_as_float(0x7f800000);
  bool found_nan = false;

  for (int c = 0; c < channels; ++c) {
    const float value = gemm_output[m * channels + c] + bias[c];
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

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
  c10::cuda::CUDAGuard device_guard(input.device());

  const int64_t batch = input.size(0);
  const int channels = static_cast<int>(input.size(1));
  const int height = static_cast<int>(input.size(2));
  const int width = static_cast<int>(input.size(3));

  const int out_channels = static_cast<int>(weight.size(0));
  const int kernel_height = static_cast<int>(weight.size(2));
  const int kernel_width = static_cast<int>(weight.size(3));

  // Conv2d defaults: stride=1, padding=0, dilation=1, groups=1.
  const int out_height = height - kernel_height + 1;
  const int out_width = width - kernel_width + 1;
  const int64_t positions =
      batch * static_cast<int64_t>(out_height) * out_width;
  const int k_size = channels * kernel_height * kernel_width;
  const int64_t column_count = positions * k_size;

  auto columns = torch::empty({positions, k_size}, input.options());
  auto gemm_output = torch::empty({positions, out_channels}, input.options());
  auto output = torch::empty(
      {batch, 1, out_height, out_width}, input.options());

  constexpr int threads = 256;
  const int im2col_blocks =
      static_cast<int>((column_count + threads - 1) / threads);

  im2col_kernel<<<im2col_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<float>(),
      columns.data_ptr<float>(),
      column_count,
      channels,
      out_height,
      out_width,
      kernel_height,
      kernel_width,
      input.stride(0),
      input.stride(1),
      input.stride(2),
      input.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Interpret the row-major buffers as column-major matrices:
  // weight is [K, out_channels], columns is [K, positions],
  // and the result is [out_channels, positions].
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const cublasStatus_t status = cublasGemmEx(
      at::cuda::getCurrentCUDABlasHandle(),
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      out_channels,
      static_cast<int>(positions),
      k_size,
      &alpha,
      weight.data_ptr<float>(),
      CUDA_R_32F,
      k_size,
      columns.data_ptr<float>(),
      CUDA_R_32F,
      k_size,
      &beta,
      gemm_output.data_ptr<float>(),
      CUDA_R_32F,
      out_channels,
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed");

  const int post_blocks =
      static_cast<int>((positions + threads - 1) / threads);
  min_tanh_kernel<<<post_blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      gemm_output.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      positions,
      out_channels);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""

_conv_extension = load_inline(
    name="inline_conv_min_double_tanh",
    cpp_sources=[_conv_cpp],
    cuda_sources=[_conv_cuda],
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
        return _conv_extension.conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
