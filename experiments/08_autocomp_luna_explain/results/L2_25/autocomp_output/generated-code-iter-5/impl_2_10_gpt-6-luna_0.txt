import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor to_channels_last(torch::Tensor x);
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

// Transpose tiles from logical [C, H*W] order to [H*W, C] order.
// Loads are coalesced across spatial positions; stores are coalesced
// across channels. The extra shared-memory column avoids bank conflicts.
__global__ void nchw_to_channels_last_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t channels,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
  constexpr int TILE = 32;
  constexpr int THREADS_Y = 8;

  __shared__ float tile[TILE][TILE + 1];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t spatial = static_cast<int64_t>(blockIdx.x) * TILE + tx;
  const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * TILE;
  const int64_t batch = blockIdx.z;
  const int64_t hw = height * width;

  // Adjacent tx values load adjacent spatial elements from each source row.
  for (int i = 0; i < TILE / THREADS_Y; ++i) {
    const int local_c = ty + i * THREADS_Y;
    const int64_t c = channel_base + local_c;
    if (c < channels && spatial < hw) {
      const int64_t h = spatial / width;
      const int64_t w = spatial - h * width;
      const int64_t offset =
          batch * stride_n + c * stride_c + h * stride_h + w * stride_w;
      tile[local_c][tx] = src[offset];
    }
  }

  __syncthreads();

  // Transpose the tile: adjacent tx values write adjacent output channels.
  const int64_t out_c = channel_base + tx;
  for (int i = 0; i < TILE / THREADS_Y; ++i) {
    const int local_s = ty + i * THREADS_Y;
    const int64_t out_s = static_cast<int64_t>(blockIdx.x) * TILE + local_s;
    if (out_c < channels && out_s < hw) {
      dst[(batch * hw + out_s) * channels + out_c] = tile[tx][local_s];
    }
  }
}

torch::Tensor to_channels_last(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 4, "input must be 4D");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");

  c10::cuda::CUDAGuard device_guard(x.device());

  if (x.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    return x;
  }

  const int64_t n = x.size(0);
  const int64_t c = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);

  auto out = torch::empty(
      {n, c, h, w},
      x.options().memory_format(at::MemoryFormat::ChannelsLast));

  if (x.numel() > 0) {
    constexpr int TILE = 32;
    constexpr int THREADS_Y = 8;
    const dim3 threads(TILE, THREADS_Y);
    const dim3 blocks(
        static_cast<unsigned int>((h * w + TILE - 1) / TILE),
        static_cast<unsigned int>((c + TILE - 1) / TILE),
        static_cast<unsigned int>(n));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    nchw_to_channels_last_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        c, h, w,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return out;
}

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

  for (int64_t c = lane; c < channels; c += kWarpSize) {
    const float v = x[base + c] + bias[c];
    if (v < min_val) {
      min_val = v;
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
    name="fused_min_double_tanh_tiled_layout_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["to_channels_last", "fused_post"],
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
        x = _fused_ext.to_channels_last(x)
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
