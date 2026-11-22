import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_min_tanh_cpp = r"""
#include <torch/extension.h>

torch::Tensor min_tanh_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_min_tanh_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void min_tanh_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int channels,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t hw = height * width;
  const int64_t n = idx / hw;
  const int64_t spatial = idx - n * hw;
  const int64_t h = spatial / width;
  const int64_t w = spatial - h * width;

  float minimum = __int_as_float(0x7f800000);
  bool found_nan = false;

  for (int c = 0; c < channels; ++c) {
    const int64_t offset =
        n * stride_n + c * stride_c + h * stride_h + w * stride_w;
    const float value = raw[offset] + bias[c];

    // Preserve the NaN-propagating behavior of torch.min.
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

torch::Tensor min_tanh_cuda(torch::Tensor raw, torch::Tensor bias) {
  c10::cuda::CUDAGuard device_guard(raw.device());

  const int64_t n = raw.size(0);
  const int channels = static_cast<int>(raw.size(1));
  const int64_t height = raw.size(2);
  const int64_t width = raw.size(3);
  const int64_t total = n * height * width;

  auto output = torch::empty({n, 1, height, width}, raw.options());

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);

  min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      raw.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      total,
      channels,
      height,
      width,
      raw.stride(0),
      raw.stride(1),
      raw.stride(2),
      raw.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""

_min_tanh_extension = load_inline(
    name="fused_channel_min_double_tanh",
    cpp_sources=[_min_tanh_cpp],
    cuda_sources=[_min_tanh_cuda],
    functions=["min_tanh_cuda"],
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
        # Allow cuDNN to use TF32 Tensor Core convolution with FP32 tensors.
        with torch.backends.cudnn.flags(allow_tf32=True):
            raw = F.conv2d(
                x,
                self.conv.weight,
                bias=None,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )

        return _min_tanh_extension.min_tanh_cuda(raw, self.conv.bias)
