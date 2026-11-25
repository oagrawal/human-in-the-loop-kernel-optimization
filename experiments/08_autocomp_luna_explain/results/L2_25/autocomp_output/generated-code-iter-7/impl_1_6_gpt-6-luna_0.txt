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

__global__ void fused_post_native_layout_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int64_t h,
    int64_t w,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 32 + lane;
  const int64_t spatial = h * w;

  float partial_min = CUDART_INF_F;

  if (idx < total) {
    const int64_t n = idx / spatial;
    const int64_t s = idx - n * spatial;
    const int64_t ih = s / w;
    const int64_t iw = s - ih * w;
    const int64_t base =
        n * stride_n + ih * stride_h + iw * stride_w;

    for (int64_t c = warp; c < channels; c += 8) {
      const float v = x[base + c * stride_c] + bias[c];
      partial_min = fminf(partial_min, v);
    }
  }

  __shared__ float partial[8][32];
  partial[warp][lane] = partial_min;
  __syncthreads();

  if (warp == 0 && idx < total) {
    float min_val = partial[0][lane];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      min_val = fminf(min_val, partial[k][lane]);
    }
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
  TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);
  const int64_t total = n * h * w;

  auto out = torch::empty({n, 1, h, w}, x.options());

  if (total > 0) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + 31) / 32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_post_native_layout_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels,
        h,
        w,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return out;
}
"""

_fused_ext = load_inline(
    name="fused_min_double_tanh_native_layout",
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
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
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
