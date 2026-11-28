import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_groupnorm(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t num_groups,
    double eps);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kChunkSize = 8192;

__global__ void transform_and_partial_stats_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    float* __restrict__ transformed,
    float* __restrict__ partials,
    int64_t group_size,
    int64_t spatial_size,
    int64_t channels_per_group,
    int64_t num_groups,
    int chunks) {
  const int block = static_cast<int>(blockIdx.x);
  const int group = block / chunks;
  const int chunk = block - group * chunks;
  const int64_t chunk_base = static_cast<int64_t>(chunk) * kChunkSize;
  const int64_t group_base = static_cast<int64_t>(group) * group_size;
  const int64_t channel_base =
      static_cast<int64_t>(group % num_groups) * channels_per_group;

  float sum = 0.0f;
  float sum_sq = 0.0f;

  for (int i = threadIdx.x; i < kChunkSize; i += blockDim.x) {
    const int64_t local = chunk_base + i;
    if (local < group_size) {
      const int64_t channel = channel_base + local / spatial_size;
      const int64_t index = group_base + local;

      const float v = (x[index] + bias[channel]) * scale[channel];
      const float s = 1.0f / (1.0f + expf(-v));

      transformed[index] = s;
      sum += s;
      sum_sq += s * s;
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
    sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
  }

  __shared__ float warp_sums[8];
  __shared__ float warp_sums_sq[8];

  if (lane == 0) {
    warp_sums[warp] = sum;
    warp_sums_sq[warp] = sum_sq;
  }
  __syncthreads();

  if (warp == 0) {
    float block_sum = threadIdx.x < 8 ? warp_sums[lane] : 0.0f;
    float block_sum_sq = threadIdx.x < 8 ? warp_sums_sq[lane] : 0.0f;

    for (int offset = 16; offset > 0; offset >>= 1) {
      block_sum += __shfl_down_sync(0xffffffff, block_sum, offset);
      block_sum_sq += __shfl_down_sync(0xffffffff, block_sum_sq, offset);
    }

    if (lane == 0) {
      const int64_t partial_index =
          (static_cast<int64_t>(group) * chunks + chunk) * 2;
      partials[partial_index] = block_sum;
      partials[partial_index + 1] = block_sum_sq;
    }
  }
}

__global__ void finalize_stats_kernel(
    const float* __restrict__ partials,
    float* __restrict__ stats,
    int chunks,
    int64_t group_size,
    float eps) {
  const int group = static_cast<int>(blockIdx.x);

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < chunks; i += blockDim.x) {
    const int64_t index = (static_cast<int64_t>(group) * chunks + i) * 2;
    sum += partials[index];
    sum_sq += partials[index + 1];
  }

  __shared__ float sums[kThreads];
  __shared__ float sums_sq[kThreads];
  sums[threadIdx.x] = sum;
  sums_sq[threadIdx.x] = sum_sq;
  __syncthreads();

  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
      sums_sq[threadIdx.x] += sums_sq[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float mean = sums[0] / static_cast<float>(group_size);
    float variance = sums_sq[0] / static_cast<float>(group_size) - mean * mean;
    variance = fmaxf(variance, 0.0f);

    stats[static_cast<int64_t>(group) * 2] = mean;
    stats[static_cast<int64_t>(group) * 2 + 1] = rsqrtf(variance + eps);
  }
}

__global__ void normalize_kernel(
    const float* __restrict__ transformed,
    const float* __restrict__ stats,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int64_t total,
    int64_t group_size,
    int64_t spatial_size,
    int64_t channels_per_group,
    int64_t num_groups) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }

  const int64_t group = index / group_size;
  const int64_t local = index - group * group_size;
  const int64_t channel =
      (group % num_groups) * channels_per_group + local / spatial_size;

  const float mean = stats[group * 2];
  const float inv_std = stats[group * 2 + 1];
  output[index] =
      (transformed[index] - mean) * inv_std * gamma[channel] + beta[channel];
}

}  // namespace

torch::Tensor fused_groupnorm(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    int64_t num_groups,
    double eps) {
  const int64_t n = x.size(0);
  const int64_t c = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);
  const int64_t spatial_size = h * w;
  const int64_t channels_per_group = c / num_groups;
  const int64_t group_size = channels_per_group * spatial_size;
  const int64_t total = n * c * spatial_size;
  const int64_t total_groups = n * num_groups;
  const int chunks = static_cast<int>((group_size + kChunkSize - 1) / kChunkSize);

  auto transformed = torch::empty_like(x);
  auto output = torch::empty_like(x);
  auto partials = torch::empty({total_groups, chunks, 2}, x.options());
  auto stats = torch::empty({total_groups, 2}, x.options());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  transform_and_partial_stats_kernel<<<total_groups * chunks, kThreads, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      scale.data_ptr<float>(),
      transformed.data_ptr<float>(),
      partials.data_ptr<float>(),
      group_size,
      spatial_size,
      channels_per_group,
      num_groups,
      chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  finalize_stats_kernel<<<total_groups, kThreads, 0, stream>>>(
      partials.data_ptr<float>(),
      stats.data_ptr<float>(),
      chunks,
      group_size,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int output_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  normalize_kernel<<<output_blocks, kThreads, 0, stream>>>(
      transformed.data_ptr<float>(),
      stats.data_ptr<float>(),
      gamma.data_ptr<float>(),
      beta.data_ptr<float>(),
      output.data_ptr<float>(),
      total,
      group_size,
      spatial_size,
      channels_per_group,
      num_groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""


_cuda_ops = load_inline(
    name="modelnew_fused_groupnorm_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_groupnorm"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        num_groups,
        bias_shape,
        scale_shape,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv(x)
        return _cuda_ops.fused_groupnorm(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
