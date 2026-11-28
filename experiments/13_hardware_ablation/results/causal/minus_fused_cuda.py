import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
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

__global__ void fused_post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + warp;

  if (idx >= total) return;

  float min_val = CUDART_INF_F;
  constexpr float cutoff = -8.0f;
  // A midpoint approximation to tanh(tanh(x)) over x <= -8.
  constexpr float saturated_result = -0.7615941f;

  if ((channels & 3) == 0) {
    const int64_t groups = channels / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* bias4 = reinterpret_cast<const float4*>(bias);

    // Probe the first 128 channels (or all channels when fewer are present).
    if (lane < groups) {
      const float4 xv = x4[idx * groups + lane];
      const float4 bv = bias4[lane];
      min_val = fminf(
          fminf(xv.x + bv.x, xv.y + bv.y),
          fminf(xv.z + bv.z, xv.w + bv.w));
    }

    if (__any_sync(0xffffffff, min_val <= cutoff)) {
      if (lane == 0) out[idx] = saturated_result;
      return;
    }

    for (int64_t g = lane + 32; g < groups; g += 32) {
      const float4 xv = x4[idx * groups + g];
      const float4 bv = bias4[g];
      min_val = fminf(min_val, xv.x + bv.x);
      min_val = fminf(min_val, xv.y + bv.y);
      min_val = fminf(min_val, xv.z + bv.z);
      min_val = fminf(min_val, xv.w + bv.w);
    }
  } else {
    if (lane < channels) {
      min_val = x[idx * channels + lane] + bias[lane];
    }

    if (__any_sync(0xffffffff, min_val <= cutoff)) {
      if (lane == 0) out[idx] = saturated_result;
      return;
    }

    for (int64_t c = lane + 32; c < channels; c += 32) {
      min_val = fminf(min_val, x[idx * channels + c] + bias[c]);
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    min_val = fminf(min_val, __shfl_down_sync(0xffffffff, min_val, offset));
  }

  if (lane == 0) {
    out[idx] = tanhf(tanhf(min_val));
  }
}

torch::Tensor fused_post(torch::Tensor x, torch::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(
      x.scalar_type() == torch::kFloat32 &&
      bias.scalar_type() == torch::kFloat32,
      "inputs must be float32");
  TORCH_CHECK(x.dim() == 4, "x must be 4D");
  TORCH_CHECK(
      x.is_contiguous(at::MemoryFormat::ChannelsLast),
      "x must be channels-last contiguous");
  TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);
  const int64_t total = n * h * w;

  auto out = torch::empty({n, 1, h, w}, x.options());

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + 7) / 8);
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
    name="ablate_minus_fused_cuda",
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
        out = conv_out + self.conv.bias.view(1, -1, 1, 1)
        return torch.tanh(torch.tanh(torch.min(out, dim=1, keepdim=True)[0]))
