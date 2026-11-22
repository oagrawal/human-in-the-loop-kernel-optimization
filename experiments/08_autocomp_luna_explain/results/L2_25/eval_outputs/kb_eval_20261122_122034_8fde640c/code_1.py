import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_conv_cpp = r"""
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

_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cstdint>

__global__ void im2col_split_kernel(
    const float* __restrict__ x,
    float* __restrict__ col_hi,
    float* __restrict__ col_lo,
    int64_t total,
    int64_t positions,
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
  if (idx >= total) return;

  const int64_t k = idx / positions;
  const int64_t pos = idx - k * positions;

  const int kw = static_cast<int>(k % kernel_w);
  const int kh = static_cast<int>((k / kernel_w) % kernel_h);
  const int ci = static_cast<int>(k / (kernel_h * kernel_w));

  const int ow = static_cast<int>(pos % out_w);
  const int oh = static_cast<int>((pos / out_w) % out_h);
  const int64_t n = pos / (static_cast<int64_t>(out_h) * out_w);

  const int ih = oh * conv_stride_h - pad_h + kh * dilation_h;
  const int iw = ow * conv_stride_w - pad_w + kw * dilation_w;

  float value = 0.0f;
  if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
    const int64_t offset =
        n * stride_n + ci * stride_c + ih * stride_h + iw * stride_w;
    value = x[offset];
  }

  const float hi = __float_to_tf32(value);
  const float lo = __float_to_tf32(value - hi);
  col_hi[idx] = hi;
  col_lo[idx] = lo;
}

__global__ void weight_split_kernel(
    const float* __restrict__ weight,
    float* __restrict__ weight_hi,
    float* __restrict__ weight_lo,
    int64_t total,
    int channels,
    int kernel_h,
    int kernel_w,
    int64_t stride_o,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int64_t ksize =
      static_cast<int64_t>(channels) * kernel_h * kernel_w;
  const int64_t oc = idx / ksize;
  const int64_t k = idx - oc * ksize;

  const int kw = static_cast<int>(k % kernel_w);
  const int kh = static_cast<int>((k / kernel_w) % kernel_h);
  const int ci = static_cast<int>(k / (kernel_h * kernel_w));

  const float value =
      weight[oc * stride_o + ci * stride_c + kh * stride_h + kw * stride_w];
  const float hi = __float_to_tf32(value);
  const float lo = __float_to_tf32(value - hi);
  weight_hi[idx] = hi;
  weight_lo[idx] = lo;
}

__global__ void min_double_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t positions,
    int channels) {
  const int64_t pos =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= positions) return;

  float minimum = __int_as_float(0x7f800000);
  bool found_nan = false;
  for (int c = 0; c < channels; ++c) {
    const float value = raw[pos * channels + c] + bias[c];
    if (value != value) {
      if (!found_nan) {
        minimum = value;
        found_nan = true;
      }
    } else if (!found_nan && value < minimum) {
      minimum = value;
    }
  }
  output[pos] = tanhf(tanhf(minimum));
}

static void run_tf32_gemm(
    cublasHandle_t handle,
    const float* a,
    const float* b,
    float* c,
    int m,
    int n,
    int k,
    float beta) {
  const float alpha = 1.0f;
  const cublasStatus_t status = cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_T,
      m, n, k,
      &alpha,
      a, CUDA_R_32F, k,
      b, CUDA_R_32F, n,
      &beta,
      c, CUDA_R_32F, m,
      CUBLAS_COMPUTE_32F_FAST_TF32,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "TF32 cuBLAS GEMM failed");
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

  const int batch = static_cast<int>(x.size(0));
  const int in_channels = static_cast<int>(x.size(1));
  const int height = static_cast<int>(x.size(2));
  const int width = static_cast<int>(x.size(3));

  const int out_channels = static_cast<int>(weight.size(0));
  const int kernel_h = static_cast<int>(weight.size(2));
  const int kernel_w = static_cast<int>(weight.size(3));

  const int out_h = static_cast<int>(
      (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1);
  const int out_w = static_cast<int>(
      (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1);
  const int64_t positions = static_cast<int64_t>(batch) * out_h * out_w;
  const int64_t ksize =
      static_cast<int64_t>(in_channels) * kernel_h * kernel_w;
  const int64_t col_total = ksize * positions;
  const int64_t weight_total = static_cast<int64_t>(out_channels) * ksize;

  TORCH_CHECK(
      positions <= INT_MAX && ksize <= INT_MAX && out_channels <= INT_MAX,
      "Convolution dimensions exceed cuBLAS limits");

  auto col_hi = torch::empty({ksize, positions}, x.options());
  auto col_lo = torch::empty_like(col_hi);
  auto weight_hi = torch::empty({out_channels, ksize}, weight.options());
  auto weight_lo = torch::empty_like(weight_hi);
  auto raw = torch::empty({positions, out_channels}, x.options());
  auto output = torch::empty({batch, 1, out_h, out_w}, x.options());

  constexpr int threads = 256;
  const int col_blocks = static_cast<int>((col_total + threads - 1) / threads);
  const int weight_blocks =
      static_cast<int>((weight_total + threads - 1) / threads);
  const int output_blocks =
      static_cast<int>((positions + threads - 1) / threads);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  im2col_split_kernel<<<col_blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      col_hi.data_ptr<float>(),
      col_lo.data_ptr<float>(),
      col_total,
      positions,
      in_channels,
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

  weight_split_kernel<<<weight_blocks, threads, 0, stream>>>(
      weight.data_ptr<float>(),
      weight_hi.data_ptr<float>(),
      weight_lo.data_ptr<float>(),
      weight_total,
      in_channels,
      kernel_h,
      kernel_w,
      weight.stride(0),
      weight.stride(1),
      weight.stride(2),
      weight.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const cublasStatus_t stream_status = cublasSetStream(handle, stream);
  TORCH_CHECK(stream_status == CUBLAS_STATUS_SUCCESS, "cuBLAS stream setup failed");

  // W_hi * Col_hi + W_hi * Col_lo + W_lo * Col_hi.
  run_tf32_gemm(
      handle, weight_hi.data_ptr<float>(), col_hi.data_ptr<float>(),
      raw.data_ptr<float>(), out_channels, static_cast<int>(positions),
      static_cast<int>(ksize), 0.0f);
  run_tf32_gemm(
      handle, weight_hi.data_ptr<float>(), col_lo.data_ptr<float>(),
      raw.data_ptr<float>(), out_channels, static_cast<int>(positions),
      static_cast<int>(ksize), 1.0f);
  run_tf32_gemm(
      handle, weight_lo.data_ptr<float>(), col_hi.data_ptr<float>(),
      raw.data_ptr<float>(), out_channels, static_cast<int>(positions),
      static_cast<int>(ksize), 1.0f);

  min_double_tanh_kernel<<<output_blocks, threads, 0, stream>>>(
      raw.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      positions,
      out_channels);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""

_conv_extension = load_inline(
    name="inline_tf32_conv_min_tanh",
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
