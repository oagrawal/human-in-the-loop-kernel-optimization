import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_hardswish(torch::Tensor conv, torch::Tensor add);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    float* __restrict__ out,
    int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = conv[i] + add[i];
    const float gate = fminf(fmaxf(v + 3.0f, 0.0f), 6.0f);
    const float hardswish = (v * gate) / 6.0f;
    out[i] = v * hardswish;
  }
}

torch::Tensor fused_add_hardswish(torch::Tensor conv, torch::Tensor add) {
  TORCH_CHECK(conv.is_cuda() && add.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(conv.scalar_type() == torch::kFloat32 &&
              add.scalar_type() == torch::kFloat32,
              "inputs must be float32");
  TORCH_CHECK(conv.is_contiguous() && add.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
  TORCH_CHECK(conv.device() == add.device(), "inputs must be on the same device");

  auto out = torch::empty(conv.sizes(), conv.options());
  const int64_t n = conv.numel();
  constexpr int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);

  if (n > 0) {
    fused_add_hardswish_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        out.data_ptr<float>(),
        n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
"""

_FUSED_EXTENSION = None


def _get_fused_extension():
    global _FUSED_EXTENSION
    if _FUSED_EXTENSION is None:
        _FUSED_EXTENSION = load_inline(
            name="fused_add_hardswish_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_add_hardswish"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _FUSED_EXTENSION


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        return _get_fused_extension().fused_add_hardswish(conv, add_input)
