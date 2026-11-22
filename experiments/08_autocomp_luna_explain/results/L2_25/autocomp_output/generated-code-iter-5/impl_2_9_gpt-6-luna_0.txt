import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_post_channels_last_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
  constexpr int kWarpSize = 32;
  constexpr int kWarpsPerBlock = 4;

  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int64_t pixel =
      static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;

  if (pixel >= total) {
    return;
  }

  float min_val = CUDART_INF_F;
  const int64_t base = pixel * channels;

  // Vector loads are aligned when each pixel begins on a float4 boundary.
  // Each warp processes 128 channels per iteration: one float4 per lane.
  if ((channels & 3) == 0) {
    const int64_t vector_limit = (channels / 128) * 128;
    for (int64_t cbase = 0; cbase < vector_limit; cbase += 128) {
      const int64_t offset = base + cbase + static_cast<int64_t>(lane) * 4;
      const float4 xv = *reinterpret_cast<const float4*>(x + offset);
      const float4 bv = *reinterpret_cast<const float4*>(bias + cbase +
                                                         static_cast<int64_t>(lane) * 4);

      float v = xv.x + bv.x;
      if (v < min_val) min_val = v;
      v = xv.y + bv.y;
      if (v < min_val) min_val = v;
      v = xv.z + bv.z;
      if (v < min_val) min_val = v;
      v = xv.w + bv.w;
      if (v < min_val) min_val = v;
    }

    // Process any channels left after the complete 128-channel chunks.
    for (int64_t c = vector_limit + lane; c < channels; c += kWarpSize) {
      const float v = x[base + c] + bias[c];
      if (v < min_val) min_val = v;
    }
  } else {
    // If pixel rows are not float4-aligned, use scalar loads throughout.
    for (int64_t c = lane; c < channels; c += kWarpSize) {
      const float v = x[base + c] + bias[c];
      if (v < min_val) min_val = v;
    }
  }

  constexpr unsigned int mask = 0xffffffffu;
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(mask, min_val, offset);
    if (other < min_val) {
      min_val = other;
    }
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

  auto out = torch::empty({n, 1, h, w}, x.options());

  if (total > 0) {
    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks =
        static_cast<int>((total + warps_per_block - 1) / warps_per_block);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_post_channels_last_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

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

        with torch.no_grad():
            self.conv.weight.data = self.conv.weight.data.contiguous(
                memory_format=torch.channels_last
            )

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
