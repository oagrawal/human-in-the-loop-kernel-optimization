import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/MemoryFormat.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
  constexpr int WARPS_PER_BLOCK = 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t pixel =
      static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;

  if (pixel >= total) return;

  // The convolution output is NHWC in memory. Each warp reduces one pixel's
  // channels, so channel loads are coalesced.
  float min_val = CUDART_INF_F;
  for (int64_t c = lane; c < channels; c += 32) {
    const float v = x[pixel * channels + c] + bias[c];
    if (v < min_val) min_val = v;
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffff, min_val, offset);
    if (other < min_val) min_val = other;
  }

  if (lane == 0) {
    out[pixel] = tanhf(tanhf(min_val));
  }
}

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
              bias.scalar_type() == torch::kFloat32,
              "inputs must be float32");
  TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
              "convolution output must be channels-last");
  TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);
  const int64_t total = n * h * w;

  auto out = torch::empty(
      {n, 1, h, w},
      x.options().memory_format(at::MemoryFormat::ChannelsLast));

  constexpr int threads = 128;
  constexpr int warps_per_block = threads / 32;
  const int blocks = static_cast<int>(
      (total + warps_per_block - 1) / warps_per_block);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fused_post_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total,
      channels);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
"""

_fused_ext = load_inline(
    name="fused_min_double_tanh_channels_last_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_post"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

        # Retain cuDNN autotuning for repeated fixed-shape inputs.
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_ext.fused_post(conv_out, self.conv.bias)
