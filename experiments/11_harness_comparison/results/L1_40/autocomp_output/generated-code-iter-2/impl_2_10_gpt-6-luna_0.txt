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

constexpr int MAX_THREADS = 256;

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

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_offset = row * n;

  float mean = 0.0f;
  float m2 = 0.0f;
  int count = 0;

  // Each thread computes a Welford partial over its strided elements.
  for (int i = tid; i < n; i += blockDim.x) {
    const float value = x[row_offset + i];
    ++count;
    const float delta = value - mean;
    mean += delta / static_cast<float>(count);
    const float delta2 = value - mean;
    m2 += delta * delta2;
  }

  __shared__ float shared_mean[MAX_THREADS];
  __shared__ float shared_m2[MAX_THREADS];
  __shared__ int shared_count[MAX_THREADS];

  shared_mean[tid] = mean;
  shared_m2[tid] = m2;
  shared_count[tid] = count;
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

  const float row_mean = shared_mean[0];
  const float invstd = rsqrtf(shared_m2[0] / static_cast<float>(n) + eps);

  // Apply normalization and the affine transform in the same kernel.
  for (int i = tid; i < n; i += blockDim.x) {
    const int index = row_offset + i;
    const float normalized = (x[index] - row_mean) * invstd;
    output[index] = normalized * weight[i] + bias[i];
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

  int threads = 1;
  while (threads < n && threads < MAX_THREADS) {
    threads <<= 1;
  }

  auto output = torch::empty(x.sizes(), x.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fused_layer_norm_kernel<<<batch, threads, 0, stream>>>(
      x.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      n,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""


_layer_norm_ext = load_inline(
    name="custom_layer_norm_fused_ext",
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
