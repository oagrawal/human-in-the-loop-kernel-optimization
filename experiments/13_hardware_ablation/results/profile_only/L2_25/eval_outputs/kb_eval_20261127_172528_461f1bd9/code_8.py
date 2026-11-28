import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor x, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_bias_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t spatial,
    int64_t channels) {
  const int64_t spatial_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t batch = blockIdx.y;

  if (spatial_idx >= spatial) {
    return;
  }

  const int64_t batch_base = batch * channels * spatial;
  float minimum = CUDART_INF_F;

  for (int64_t c = 0; c < channels; ++c) {
    const float value = x[batch_base + c * spatial + spatial_idx] + bias[c];

    // Match the NaN-propagating behavior of a channel-wise minimum.
    if (isnan(value)) {
      minimum = value;
    } else if (!isnan(minimum) && value < minimum) {
      minimum = value;
    }
  }

  out[batch * spatial + spatial_idx] = tanhf(tanhf(minimum));
}

torch::Tensor fused_post_cuda(torch::Tensor x, torch::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kFloat, "expected float32 convolution output");
  TORCH_CHECK(bias.scalar_type() == at::kFloat, "expected float32 bias");
  TORCH_CHECK(x.dim() == 4, "expected NCHW convolution output");

  c10::cuda::CUDAGuard device_guard(x.device());

  auto x_contig = x.contiguous();
  auto bias_contig = bias.contiguous();

  const int64_t n = x_contig.size(0);
  const int64_t channels = x_contig.size(1);
  const int64_t h = x_contig.size(2);
  const int64_t w = x_contig.size(3);
  const int64_t spatial = h * w;

  TORCH_CHECK(bias_contig.numel() == channels, "bias size must match channels");

  auto out = torch::empty({n, 1, h, w}, x_contig.options());

  constexpr int threads = 256;
  const dim3 blocks(
      static_cast<unsigned int>((spatial + threads - 1) / threads),
      static_cast<unsigned int>(n));

  fused_bias_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x_contig.data_ptr<float>(),
      bias_contig.data_ptr<float>(),
      out.data_ptr<float>(),
      spatial,
      channels);

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""

_fused_post = load_inline(
    name="fused_conv_post_cuda",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_post.fused_post_cuda(conv_out, self.conv.bias)
