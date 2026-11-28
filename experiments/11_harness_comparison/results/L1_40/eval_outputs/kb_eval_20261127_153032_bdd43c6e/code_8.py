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

__device__ __forceinline__ void combine_welford(
    float& mean_a, float& m2_a, int& count_a,
    float mean_b, float m2_b, int count_b) {
  if (count_b == 0) return;
  if (count_a == 0) {
    mean_a = mean_b;
    m2_a = m2_b;
    count_a = count_b;
    return;
  }

  const int total = count_a + count_b;
  const float delta = mean_b - mean_a;
  const float na = static_cast<float>(count_a);
  const float nb = static_cast<float>(count_b);
  const float nt = static_cast<float>(total);

  mean_a += delta * (nb / nt);
  m2_a += m2_b + delta * delta * (na * nb / nt);
  count_a = total;
}

// Accumulate deviations from a chunk-local anchor in parallel. Centering
// before forming the second moment avoids cancellation from global
// E[x^2] - E[x]^2 for inputs with a nonzero mean.
__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_mean,
    float* __restrict__ partial_m2,
    int n,
    int chunks) {
  const int block = blockIdx.x;
  const int row = block / chunks;
  const int chunk = block - row * chunks;
  const int start = chunk * CHUNK_SIZE;
  const int end = (start + CHUNK_SIZE < n) ? start + CHUNK_SIZE : n;
  const int row_offset = row * n;

  const float anchor = x[row_offset + start];

  float sum_delta = 0.0f;
  float sum_delta2 = 0.0f;
  int count = 0;

  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    const float delta = x[row_offset + i] - anchor;
    sum_delta += delta;
    sum_delta2 = fmaf(delta, delta, sum_delta2);
    ++count;
  }

  __shared__ float shared_sum[PARTIAL_THREADS];
  __shared__ float shared_sum2[PARTIAL_THREADS];
  __shared__ int shared_count[PARTIAL_THREADS];

  const int tid = threadIdx.x;
  shared_sum[tid] = sum_delta;
  shared_sum2[tid] = sum_delta2;
  shared_count[tid] = count;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_sum[tid] += shared_sum[tid + stride];
      shared_sum2[tid] += shared_sum2[tid + stride];
      shared_count[tid] += shared_count[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int total_count = shared_count[0];
    const float inv_count = 1.0f / static_cast<float>(total_count);
    const float mean_delta = shared_sum[0] * inv_count;
    float m2 = shared_sum2[0] - shared_sum[0] * mean_delta;
    m2 = fmaxf(m2, 0.0f);

    const int index = row * chunks + chunk;
    partial_mean[index] = anchor + mean_delta;
    partial_m2[index] = m2;
  }
}

__global__ void combine_stats_kernel(
    const float* __restrict__ partial_mean,
    const float* __restrict__ partial_m2,
    float* __restrict__ row_stats,
    int n,
    int chunks,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int index = row * chunks + tid;

  __shared__ float shared_mean[1024];
  __shared__ float shared_m2[1024];
  __shared__ int shared_count[1024];

  if (tid < chunks) {
    const int start = tid * CHUNK_SIZE;
    const int count = (start + CHUNK_SIZE < n) ? CHUNK_SIZE : n - start;
    shared_mean[tid] = partial_mean[index];
    shared_m2[tid] = partial_m2[index];
    shared_count[tid] = count;
  } else {
    shared_mean[tid] = 0.0f;
    shared_m2[tid] = 0.0f;
    shared_count[tid] = 0;
  }
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      combine_welford(
          shared_mean[tid], shared_m2[tid], shared_count[tid],
          shared_mean[tid + stride], shared_m2[tid + stride],
          shared_count[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float variance = shared_m2[0] / static_cast<float>(n);
    row_stats[row * 2] = shared_mean[0];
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
  auto partial_mean = torch::empty({batch, chunks}, partial_options);
  auto partial_m2 = torch::empty({batch, chunks}, partial_options);
  auto row_stats = torch::empty({batch, 2}, partial_options);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  partial_stats_kernel<<<batch * chunks, PARTIAL_THREADS, 0, stream>>>(
      x.data_ptr<float>(),
      partial_mean.data_ptr<float>(),
      partial_m2.data_ptr<float>(),
      n,
      chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int combine_threads = 1;
  while (combine_threads < chunks) combine_threads <<= 1;
  combine_stats_kernel<<<batch, combine_threads, 0, stream>>>(
      partial_mean.data_ptr<float>(),
      partial_m2.data_ptr<float>(),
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
    name="custom_layer_norm_shifted_stats_ext",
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
