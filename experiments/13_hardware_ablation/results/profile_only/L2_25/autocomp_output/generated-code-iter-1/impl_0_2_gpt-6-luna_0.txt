import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_fused_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int channels,
    int64_t spatial_size) {
  int64_t pos = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= total_positions) return;

  const int64_t batch = pos / spatial_size;
  const int64_t spatial = pos - batch * spatial_size;
  const int64_t batch_offset = batch * channels * spatial_size;

  float minimum = CUDART_INF_F;
  for (int c = 0; c < channels; ++c) {
    float value = x[batch_offset + static_cast<int64_t>(c) * spatial_size + spatial]
                + bias[c];
    minimum = fminf(minimum, value);
  }

  out[pos] = tanhf(tanhf(minimum));
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t batch = x.size(0);
  const int channels = static_cast<int>(x.size(1));
  const int64_t height = x.size(2);
  const int64_t width = x.size(3);
  const int64_t spatial_size = height * width;
  const int64_t total_positions = batch * spatial_size;

  auto out = torch::empty({batch, 1, height, width}, x.options());

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total_positions + threads - 1) / threads);
  fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total_positions,
      channels,
      spatial_size);

  return out;
}
"""

_fused_cpp_source = r"""
torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);
"""

_fused_ops = load_inline(
    name="fused_conv_min_tanh_ops",
    cpp_sources=_fused_cpp_source,
    cuda_sources=_fused_source,
    functions=["fused_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_ops.fused_min_tanh(conv_out, self.conv.bias)
