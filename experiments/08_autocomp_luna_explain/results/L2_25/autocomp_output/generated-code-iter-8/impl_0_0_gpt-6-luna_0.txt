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

__global__ void fused_post_nchw_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels,
    int64_t spatial) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += step) {
    const int64_t n = idx / spatial;
    const int64_t pos = idx - n * spatial;
    const int64_t base = n * channels * spatial + pos;

    float min_val = x[base] + bias[0];
    for (int64_t c = 1; c < channels; ++c) {
      min_val = fminf(min_val, x[base + c * spatial] + bias[c]);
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
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous in NCHW format");
  TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t channels = x.size(1);
  const int64_t h = x.size(2);
  const int64_t w = x.size(3);
  const int64_t spatial = h * w;
  const int64_t total = n * spatial;

  TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

  auto out = torch::empty({n, 1, h, w}, x.options());

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fused_post_nchw_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total,
      channels,
      spatial);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
"""

_fused_ext = load_inline(
    name="fused_min_double_tanh_nchw",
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
        x = x.contiguous()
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
