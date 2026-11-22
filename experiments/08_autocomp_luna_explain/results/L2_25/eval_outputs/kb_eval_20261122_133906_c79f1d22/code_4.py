import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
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

__global__ void nchw_to_nhwc_tiled_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t s0,
    int64_t s1,
    int64_t s2,
    int64_t s3) {
  // Shared-memory transpose tile; padding avoids bank conflicts.
  __shared__ float tile[32][33];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t spatial = h * w;
  const int64_t batch = blockIdx.z;

  // Read contiguous spatial positions from NCHW input.
  for (int lc = ty; lc < 32; lc += blockDim.y) {
    const int64_t channel = static_cast<int64_t>(blockIdx.y) * 32 + lc;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 32 + tx;
    if (channel < c && p < spatial) {
      const int64_t ih = p / w;
      const int64_t iw = p - ih * w;
      tile[lc][tx] =
          x[batch * s0 + channel * s1 + ih * s2 + iw * s3];
    }
  }

  __syncthreads();

  // Transpose in shared memory and write contiguous channels-last output.
  for (int lp = ty; lp < 32; lp += blockDim.y) {
    const int64_t p = static_cast<int64_t>(blockIdx.x) * 32 + lp;
    const int64_t channel = static_cast<int64_t>(blockIdx.y) * 32 + tx;
    if (channel < c && p < spatial) {
      out[batch * c * spatial + p * c + channel] = tile[tx][lp];
    }
  }
}

__global__ void fused_post_nhwc_kernel(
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

  if ((channels & 3) == 0) {
    const int64_t groups = channels / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* bias4 = reinterpret_cast<const float4*>(bias);

    for (int64_t g = lane; g < groups; g += 32) {
      const float4 xv = x4[idx * groups + g];
      const float4 bv = bias4[g];

      min_val = fminf(min_val, xv.x + bv.x);
      min_val = fminf(min_val, xv.y + bv.y);
      min_val = fminf(min_val, xv.z + bv.z);
      min_val = fminf(min_val, xv.w + bv.w);
    }
  } else {
    for (int64_t ch = lane; ch < channels; ch += 32) {
      min_val = fminf(min_val, x[idx * channels + ch] + bias[ch]);
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    min_val = fminf(min_val, __shfl_down_sync(0xffffffff, min_val, offset));
  }

  if (lane == 0) {
    out[idx] = tanhf(tanhf(min_val));
  }
}

torch::Tensor to_channels_last(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(x.dim() == 4, "x must be 4D");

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

  dim3 threads(32, 8);
  dim3 blocks(
      static_cast<unsigned int>((h * w + 31) / 32),
      static_cast<unsigned int>((c + 31) / 32),
      static_cast<unsigned int>(n));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  nchw_to_nhwc_tiled_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      out.data_ptr<float>(),
      n, c, h, w,
      x.stride(0), x.stride(1), x.stride(2), x.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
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

  fused_post_nhwc_kernel<<<blocks, threads, 0, stream>>>(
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
    name="fused_min_double_tanh_tiled_input",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["to_channels_last", "fused_post"],
    with_cuda=True,
    extra_cuda_cflags=["-O3", "--use_fast_math"],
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
