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

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int lanes_per_pixel) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int lane_in_group = lane & (lanes_per_pixel - 1);
  const int pixel_in_warp = lane / lanes_per_pixel;
  const int pixels_per_warp = 32 / lanes_per_pixel;

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes_per_pixel) +
      static_cast<int64_t>(warp) * pixels_per_warp + pixel_in_warp;

  float min_val = CUDART_INF_F;

  if (idx < total) {
    if ((channels & 3) == 0) {
      const int64_t groups = channels / 4;
      const float4* x4 = reinterpret_cast<const float4*>(x);
      const float4* bias4 = reinterpret_cast<const float4*>(bias);

      for (int64_t g = lane_in_group; g < groups; g += lanes_per_pixel) {
        const float4 xv = x4[idx * groups + g];
        const float4 bv = bias4[g];

        min_val = fminf(min_val, xv.x + bv.x);
        min_val = fminf(min_val, xv.y + bv.y);
        min_val = fminf(min_val, xv.z + bv.z);
        min_val = fminf(min_val, xv.w + bv.w);
      }
    } else {
      for (int64_t c = lane_in_group; c < channels; c += lanes_per_pixel) {
        min_val = fminf(min_val, x[idx * channels + c] + bias[c]);
      }
    }
  }

  for (int offset = lanes_per_pixel >> 1; offset > 0; offset >>= 1) {
    min_val = fminf(
        min_val,
        __shfl_down_sync(0xffffffff, min_val, offset, lanes_per_pixel));
  }

  if (lane_in_group == 0 && idx < total) {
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

  const int64_t channel_tile = (channels & 3) == 0 ? channels / 4 : channels;
  int lanes_per_pixel = 1;
  while (lanes_per_pixel < channel_tile && lanes_per_pixel < 32) {
    lanes_per_pixel <<= 1;
  }

  auto out = torch::empty({n, 1, h, w}, x.options());

  constexpr int threads = 256;
  const int64_t outputs_per_block = threads / lanes_per_pixel;
  const int blocks = static_cast<int>(
      (total + outputs_per_block - 1) / outputs_per_block);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fused_post_nhwc_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total,
      channels,
      lanes_per_pixel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
"""

_fused_ext = load_inline(
    name="fused_min_double_tanh_subwarp",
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
