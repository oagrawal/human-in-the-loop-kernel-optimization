import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int64_t groups,
    double eps);

torch::Tensor fused_norm(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int64_t groups,
    double eps) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "expected float32 input");
  TORCH_CHECK(x.is_contiguous(), "expected contiguous input");
  TORCH_CHECK(groups > 0 && x.size(1) % groups == 0,
              "groups must divide the channel count");
  return fused_norm_cuda(x, bias, scale, gn_weight, gn_bias, groups, eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_norm", &fused_norm, "Fused pointwise transforms and GroupNorm");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>

namespace {

constexpr int kBlock = 256;
constexpr int kChunk = 8192;

struct Pair {
  float sum;
  float sum_sq;
};

struct PairAdd {
  __device__ __forceinline__ Pair operator()(const Pair& a, const Pair& b) const {
    return {a.sum + b.sum, a.sum_sq + b.sum_sq};
  }
};

// Apply bias, scale, and sigmoid while computing partial moments for each
// batch/group/chunk.
__global__ void preprocess_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    float* __restrict__ temp,
    float* __restrict__ partials,
    int channels,
    int spatial,
    int groups,
    int channels_per_group,
    int group_size,
    int chunks) {
  using Reducer = cub::BlockReduce<Pair, kBlock>;
  __shared__ typename Reducer::TempStorage reduce_storage;

  const int chunk = blockIdx.x;
  const int ng = blockIdx.y;
  const int n = ng / groups;
  const int group = ng % groups;
  const int start = chunk * kChunk;
  const int end = (start + kChunk < group_size) ? start + kChunk : group_size;
  const int base = (n * channels + group * channels_per_group) * spatial;

  Pair local{0.0f, 0.0f};
  for (int i = start + threadIdx.x; i < end; i += kBlock) {
    const int channel = group * channels_per_group + i / spatial;
    const float z = (x[base + i] + bias[channel]) * scale[channel];
    const float value = 1.0f / (1.0f + __expf(-z));
    temp[base + i] = value;
    local.sum += value;
    local.sum_sq += value * value;
  }

  const Pair total = Reducer(reduce_storage).Reduce(local, PairAdd{});
  if (threadIdx.x == 0) {
    const int p = (ng * chunks + chunk) * 2;
    partials[p] = total.sum;
    partials[p + 1] = total.sum_sq;
  }
}

// Combine the partial moments and normalize each output chunk.
__global__ void normalize_kernel(
    const float* __restrict__ temp,
    const float* __restrict__ partials,
    const float* __restrict__ weight,
    const float* __restrict__ gn_bias,
    float* __restrict__ output,
    int channels,
    int spatial,
    int groups,
    int channels_per_group,
    int group_size,
    int chunks,
    float eps) {
  using Reducer = cub::BlockReduce<Pair, kBlock>;
  __shared__ typename Reducer::TempStorage reduce_storage;
  __shared__ float stats[2];

  const int chunk = blockIdx.x;
  const int ng = blockIdx.y;
  const int n = ng / groups;
  const int group = ng % groups;

  Pair local{0.0f, 0.0f};
  for (int j = threadIdx.x; j < chunks; j += kBlock) {
    const int p = (ng * chunks + j) * 2;
    local.sum += partials[p];
    local.sum_sq += partials[p + 1];
  }

  const Pair total = Reducer(reduce_storage).Reduce(local, PairAdd{});
  if (threadIdx.x == 0) {
    const float mean = total.sum / group_size;
    const float variance =
        fmaxf(total.sum_sq / group_size - mean * mean, 0.0f);
    stats[0] = mean;
    stats[1] = rsqrtf(variance + eps);
  }
  __syncthreads();

  const int start = chunk * kChunk;
  const int end = (start + kChunk < group_size) ? start + kChunk : group_size;
  const int base = (n * channels + group * channels_per_group) * spatial;

  for (int i = start + threadIdx.x; i < end; i += kBlock) {
    const int channel = group * channels_per_group + i / spatial;
    const float normalized = (temp[base + i] - stats[0]) * stats[1];
    output[base + i] = normalized * weight[channel] + gn_bias[channel];
  }
}

}  // namespace

torch::Tensor fused_norm_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int64_t groups,
    double eps) {
  const int n = static_cast<int>(x.size(0));
  const int channels = static_cast<int>(x.size(1));
  const int spatial = static_cast<int>(x.size(2) * x.size(3));
  const int group_count = static_cast<int>(groups);
  const int channels_per_group = channels / group_count;
  const int group_size = channels_per_group * spatial;
  const int chunks = (group_size + kChunk - 1) / kChunk;
  const int ng = n * group_count;

  auto temp = torch::empty_like(x);
  auto output = torch::empty_like(x);
  auto partials = torch::empty(
      {static_cast<int64_t>(ng) * chunks * 2}, x.options());

  const dim3 grid(chunks, ng);
  const auto stream = at::cuda::getCurrentCUDAStream();

  preprocess_kernel<<<grid, kBlock, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      scale.data_ptr<float>(),
      temp.data_ptr<float>(),
      partials.data_ptr<float>(),
      channels,
      spatial,
      group_count,
      channels_per_group,
      group_size,
      chunks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  normalize_kernel<<<grid, kBlock, 0, stream>>>(
      temp.data_ptr<float>(),
      partials.data_ptr<float>(),
      gn_weight.data_ptr<float>(),
      gn_bias.data_ptr<float>(),
      output.data_ptr<float>(),
      channels,
      spatial,
      group_count,
      channels_per_group,
      group_size,
      chunks,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}
"""


_extension = None


def _get_extension():
    global _extension
    if _extension is None:
        _extension = load_inline(
            name="fused_pointwise_groupnorm_cuda",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _extension


class ModelNew(nn.Module):
    """cuDNN convolution followed by fused pointwise transforms and GroupNorm."""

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
        return _get_extension().fused_norm(
            x,
            self.bias,
            self.scale,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps,
        )
