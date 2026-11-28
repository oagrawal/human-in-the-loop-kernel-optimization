import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
#include <torch/extension.h>

torch::Tensor layer_norm_cuda_impl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);

torch::Tensor layer_norm(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
  return layer_norm_cuda_impl(x, weight, bias, eps);
}
"""


_layer_norm_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int CHUNK_SIZE = 8192;
constexpr int PARTIAL_THREADS = 256;

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq,
    int n,
    int chunks) {
  const int block = blockIdx.x;
  const int row = block / chunks;
  const int chunk = block - row * chunks;
  const int start = chunk * CHUNK_SIZE;
  const int end = (start + CHUNK_SIZE < n) ? start + CHUNK_SIZE : n;
  const int row_offset = row * n;

  const float reference = x[row_offset];
  float sum = 0.0f;
  float sum_sq = 0.0f;

  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    const float delta = x[row_offset + i] - reference;
    sum += delta;
    sum_sq = fmaf(delta, delta, sum_sq);
  }

  __shared__ float shared_sum[PARTIAL_THREADS];
  __shared__ float shared_sq[PARTIAL_THREADS];

  const int tid = threadIdx.x;
  shared_sum[tid] = sum;
  shared_sq[tid] = sum_sq;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sum[tid] += shared_sum[tid + stride];
      shared_sq[tid] += shared_sq[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int index = row * chunks + chunk;
    partial_sum[index] = shared_sum[0];
    partial_sq[index] = shared_sq[0];
  }
}

__global__ void combine_stats_kernel(
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq,
    const float* __restrict__ x,
    float* __restrict__ row_stats,
    int n,
    int chunks,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int index = row * chunks + tid;

  __shared__ float shared_sum[1024];
  __shared__ float shared_sq[1024];

  if (tid < chunks) {
    shared_sum[tid] = partial_sum[index];
    shared_sq[tid] = partial_sq[index];
  } else {
    shared_sum[tid] = 0.0f;
    shared_sq[tid] = 0.0f;
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sum[tid] += shared_sum[tid + stride];
      shared_sq[tid] += shared_sq[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float reference = x[row * n];
    const float mean_delta = shared_sum[0] / static_cast<float>(n);
    float variance =
        shared_sq[0] / static_cast<float>(n) - mean_delta * mean_delta;
    variance = fmaxf(variance, 0.0f);

    row_stats[row * 2] = reference + mean_delta;
    row_stats[row * 2 + 1] = rsqrtf(variance + eps);
  }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ row_stats,
    float* __restrict__ output,
    int n,
    int chunks) {
  const int block = blockIdx.x;
  const int row = block / chunks;
  const int chunk = block - row * chunks;
  const int start = chunk * CHUNK_SIZE;
  const int end = (start + CHUNK_SIZE < n) ? start + CHUNK_SIZE : n;
  const int row_offset = row * n;

  const float mean = row_stats[row * 2];
  const float invstd = row_stats[row * 2 + 1];

  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    const int input_index = row_offset + i;
    const float normalized = (x[input_index] - mean) * invstd;
    output[input_index] = normalized * weight[i] + bias[i];
  }
}

torch::Tensor layer_norm_cuda_impl(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
  const c10::cuda::CUDAGuard device_guard(x.device());

  const int batch = static_cast<int>(x.size(0));
  const int n = static_cast<int>(x.numel() / batch);
  const int chunks = (n + CHUNK_SIZE - 1) / CHUNK_SIZE;

  auto output = torch::empty_like(x);
  auto partial_options = x.options().dtype(torch::kFloat32);
  auto partial_sum = torch::empty({batch, chunks}, partial_options);
  auto partial_sq = torch::empty({batch, chunks}, partial_options);
  auto row_stats = torch::empty({batch, 2}, partial_options);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  partial_stats_kernel<<<batch * chunks, PARTIAL_THREADS, 0, stream>>>(
      x.data_ptr<float>(),
      partial_sum.data_ptr<float>(),
      partial_sq.data_ptr<float>(),
      n,
      chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int combine_threads = 1;
  while (combine_threads < chunks) {
    combine_threads <<= 1;
  }
  combine_stats_kernel<<<batch, combine_threads, 0, stream>>>(
      partial_sum.data_ptr<float>(),
      partial_sq.data_ptr<float>(),
      x.data_ptr<float>(),
      row_stats.data_ptr<float>(),
      n,
      chunks,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  normalize_kernel<<<batch * chunks, PARTIAL_THREADS, 0, stream>>>(
      x.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      row_stats.data_ptr<float>(),
      output.data_ptr<float>(),
      n,
      chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""


_layer_norm_ext = load_inline(
    name="custom_layer_norm_centered_stats_ext",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda,
    functions=["layer_norm"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _layer_norm_ext.layer_norm(
            x, self.ln.weight, self.ln.bias, self.ln.eps
        )
