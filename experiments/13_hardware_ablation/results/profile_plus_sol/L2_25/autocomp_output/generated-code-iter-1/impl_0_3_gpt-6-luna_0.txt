import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

void fused_conv_launch(
    const float* x,
    const float* weight,
    const float* bias,
    float* output,
    int batch,
    int in_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_height,
    int out_width,
    cudaStream_t stream);

torch::Tensor fused_conv_min_tanh(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
              "all inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
              weight.scalar_type() == torch::kFloat32 &&
              bias.scalar_type() == torch::kFloat32,
              "all inputs must be float32");
  TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
              "unexpected input dimensions");
  TORCH_CHECK(weight.size(0) == 64,
              "this kernel expects 64 output channels");

  x = x.contiguous();
  weight = weight.contiguous();
  bias = bias.contiguous();

  const int batch = static_cast<int>(x.size(0));
  const int in_channels = static_cast<int>(x.size(1));
  const int height = static_cast<int>(x.size(2));
  const int width = static_cast<int>(x.size(3));
  const int kernel_h = static_cast<int>(weight.size(2));
  const int kernel_w = static_cast<int>(weight.size(3));
  const int out_height = height - kernel_h + 1;
  const int out_width = width - kernel_w + 1;

  TORCH_CHECK(weight.size(1) == in_channels, "channel count mismatch");
  TORCH_CHECK(out_height > 0 && out_width > 0, "kernel is larger than input");

  c10::cuda::CUDAGuard device_guard(x.device());
  auto output = torch::empty(
      {batch, 1, out_height, out_width}, x.options());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  fused_conv_launch(
      x.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      batch,
      in_channels,
      height,
      width,
      kernel_h,
      kernel_w,
      out_height,
      out_width,
      stream);

  return output;
}
"""

_fused_cuda_source = r"""
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_height,
    int out_width) {
  constexpr int TILE_M = 64;
  constexpr int TILE_N = 64;
  constexpr int TILE_K = 16;

  const int total_m = batch * out_height * out_width;
  const int total_k = in_channels * kernel_h * kernel_w;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;

  __shared__ __align__(32) float shared_a[TILE_M * TILE_K];
  __shared__ __align__(32) float shared_b[TILE_K * TILE_N];
  __shared__ __align__(32) float shared_c[TILE_M * TILE_N];

  wmma::fragment<
      wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>
      a_frag;
  wmma::fragment<
      wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major>
      b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.0f);

  const int spatial_size = out_height * out_width;

  for (int k_base = 0; k_base < total_k; k_base += TILE_K) {
    for (int i = tid; i < TILE_M * TILE_K; i += blockDim.x) {
      const int local_m = i / TILE_K;
      const int local_k = i % TILE_K;
      const int global_m = blockIdx.x * TILE_M + local_m;
      const int global_k = k_base + local_k;

      float value = 0.0f;
      if (global_m < total_m && global_k < total_k) {
        const int batch_idx = global_m / spatial_size;
        const int spatial_idx = global_m - batch_idx * spatial_size;
        const int out_y = spatial_idx / out_width;
        const int out_x = spatial_idx - out_y * out_width;

        const int kernel_area = kernel_h * kernel_w;
        const int in_channel = global_k / kernel_area;
        const int kernel_idx = global_k - in_channel * kernel_area;
        const int kernel_y = kernel_idx / kernel_w;
        const int kernel_x = kernel_idx - kernel_y * kernel_w;

        const int input_idx =
            ((batch_idx * in_channels + in_channel) * height +
             (out_y + kernel_y)) * width + (out_x + kernel_x);
        value = x[input_idx];
      }
      shared_a[i] = value;
    }

    for (int i = tid; i < TILE_K * TILE_N; i += blockDim.x) {
      const int local_k = i / TILE_N;
      const int out_channel = i % TILE_N;
      const int global_k = k_base + local_k;
      shared_b[i] = global_k < total_k
          ? weight[out_channel * total_k + global_k]
          : 0.0f;
    }

    __syncthreads();

    #pragma unroll
    for (int k_inner = 0; k_inner < TILE_K; k_inner += 8) {
      const float* a_ptr =
          shared_a + warp_m * 16 * TILE_K + k_inner;
      const float* b_ptr =
          shared_b + warp_n * 16 + k_inner * TILE_N;

      wmma::load_matrix_sync(a_frag, a_ptr, TILE_K);
      wmma::load_matrix_sync(b_frag, b_ptr, TILE_N);
      wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    __syncthreads();
  }

  float* c_ptr = shared_c + warp_m * 16 * TILE_N + warp_n * 16;
  wmma::store_matrix_sync(c_ptr, acc_frag, TILE_N, wmma::mem_row_major);
  __syncthreads();

  if (tid < TILE_M) {
    const int global_m = blockIdx.x * TILE_M + tid;
    if (global_m < total_m) {
      float minimum = shared_c[tid * TILE_N] + bias[0];
      #pragma unroll
      for (int channel = 1; channel < TILE_N; ++channel) {
        const float value = shared_c[tid * TILE_N + channel] + bias[channel];
        minimum = fminf(minimum, value);
      }
      output[global_m] = tanhf(tanhf(minimum));
    }
  }
}

void fused_conv_launch(
    const float* x,
    const float* weight,
    const float* bias,
    float* output,
    int batch,
    int in_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_height,
    int out_width,
    cudaStream_t stream) {
  const int total_m = batch * out_height * out_width;
  const int blocks = (total_m + 63) / 64;
  fused_conv_min_tanh_kernel<<<blocks, 512, 0, stream>>>(
      x,
      weight,
      bias,
      output,
      batch,
      in_channels,
      height,
      width,
      kernel_h,
      kernel_w,
      out_height,
      out_width);
}
"""

_fused_extension = load_inline(
    name="fused_conv_min_tanh_tf32",
    cpp_sources=_fused_cpp_source,
    cuda_sources=_fused_cuda_source,
    functions=["fused_conv_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_extension.fused_conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
