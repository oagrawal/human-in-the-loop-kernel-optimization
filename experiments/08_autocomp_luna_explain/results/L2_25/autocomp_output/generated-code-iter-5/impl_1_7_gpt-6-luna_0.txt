import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
torch::Tensor fused_conv_min(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_conv_min_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_pixels,
    int64_t hin,
    int64_t win,
    int64_t cin,
    int64_t hout,
    int64_t wout,
    int64_t cout,
    int64_t kh,
    int64_t kw,
    int64_t cin_per_group,
    int64_t cout_per_group,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
  constexpr int kWarps = 8;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int64_t pixel = static_cast<int64_t>(blockIdx.x);
  if (pixel >= total_pixels) return;

  const int64_t spatial = hout * wout;
  const int64_t n = pixel / spatial;
  const int64_t rem = pixel - n * spatial;
  const int64_t oh = rem / wout;
  const int64_t ow = rem - oh * wout;

  const int64_t ih0 = oh * stride_h - pad_h;
  const int64_t iw0 = ow * stride_w - pad_w;

  float channel_min = CUDART_INF_F;

  // Each warp computes one output channel at a time. The eight warps form
  // an output-channel tile; successive tiles update the running minimum.
  for (int64_t oc_base = 0; oc_base < cout; oc_base += kWarps) {
    const int64_t oc = oc_base + warp;
    float acc = 0.0f;

    if (oc < cout) {
      for (int64_t ky = 0; ky < kh; ++ky) {
        const int64_t ih = ih0 + ky * dilation_h;
        if (ih < 0 || ih >= hin) continue;

        for (int64_t kx = 0; kx < kw; ++kx) {
          const int64_t iw = iw0 + kx * dilation_w;
          if (iw < 0 || iw >= win) continue;

          const int64_t group = oc / cout_per_group;
          const int64_t input_base =
              ((n * hin + ih) * win + iw) * cin + group * cin_per_group;
          const int64_t weight_base =
              oc * (kh * kw * cin_per_group) +
              (ky * kw + kx) * cin_per_group;

          // Input and weights are channels-last, so adjacent lanes access
          // adjacent input channels.
          for (int64_t c = lane; c < cin_per_group; c += 32) {
            acc = fmaf(x[input_base + c], weight[weight_base + c], acc);
          }
        }
      }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (lane == 0 && oc < cout) {
      channel_min = fminf(channel_min, acc + bias[oc]);
    }
  }

  __shared__ float warp_mins[kWarps];
  if (lane == 0) {
    warp_mins[warp] = channel_min;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < kWarps) ? warp_mins[lane] : CUDART_INF_F;
    for (int offset = 16; offset > 0; offset >>= 1) {
      v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    if (lane == 0) {
      out[pixel] = tanhf(tanhf(v));
    }
  }
}

torch::Tensor fused_conv_min(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t groups) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && bias.is_cuda(),
              "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
              weight.scalar_type() == torch::kFloat32 &&
              bias.scalar_type() == torch::kFloat32,
              "inputs must be float32");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t cin = x.size(1);
  const int64_t hin = x.size(2);
  const int64_t win = x.size(3);
  const int64_t cout = weight.size(0);
  const int64_t cin_per_group = cin / groups;
  const int64_t cout_per_group = cout / groups;
  const int64_t kh = weight.size(2);
  const int64_t kw = weight.size(3);

  const int64_t hout =
      (hin + 2 * pad_h - dilation_h * (kh - 1) - 1) / stride_h + 1;
  const int64_t wout =
      (win + 2 * pad_w - dilation_w * (kw - 1) - 1) / stride_w + 1;
  const int64_t total_pixels = n * hout * wout;

  auto out = torch::empty({n, 1, hout, wout}, x.options());

  constexpr int threads = 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fused_conv_min_kernel<<<static_cast<unsigned int>(total_pixels),
                          threads, 0, stream>>>(
      x.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total_pixels,
      hin,
      win,
      cin,
      hout,
      wout,
      cout,
      kh,
      kw,
      cin_per_group,
      cout_per_group,
      stride_h,
      stride_w,
      pad_h,
      pad_w,
      dilation_h,
      dilation_w);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
"""

_fused_ext = load_inline(
    name="fused_conv_min_double_tanh_cuda",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_min"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _fused_ext.fused_conv_min(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.groups,
        )
