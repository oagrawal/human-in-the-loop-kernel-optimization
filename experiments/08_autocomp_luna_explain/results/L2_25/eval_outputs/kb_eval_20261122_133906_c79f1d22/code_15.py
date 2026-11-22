import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
torch::Tensor fused_conv_post(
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

__global__ void fused_conv_post_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t input_h,
    int64_t input_w,
    int64_t input_channels,
    int64_t output_h,
    int64_t output_w,
    int64_t output_channels,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t channels_per_group,
    int64_t outputs_per_group,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t pos = static_cast<int64_t>(blockIdx.x) * 4 + warp;

  if (pos >= total) {
    return;
  }

  const int64_t spatial_size = output_h * output_w;
  const int64_t batch = pos / spatial_size;
  const int64_t out_y = (pos % spatial_size) / output_w;
  const int64_t out_x = pos % output_w;

  float local_min = CUDART_INF_F;

  // A warp handles one output position. Each lane processes output channels
  // separated by 32, maintaining the minimum without materializing conv output.
  for (int64_t oc = lane; oc < output_channels; oc += 32) {
    float acc = 0.0f;
    const int64_t group = oc / outputs_per_group;
    const int64_t input_channel_base = group * channels_per_group;

    for (int64_t ky = 0; ky < kernel_h; ++ky) {
      const int64_t in_y = out_y * stride_h - pad_h + ky * dilation_h;
      if (in_y < 0 || in_y >= input_h) {
        continue;
      }

      for (int64_t kx = 0; kx < kernel_w; ++kx) {
        const int64_t in_x = out_x * stride_w - pad_w + kx * dilation_w;
        if (in_x < 0 || in_x >= input_w) {
          continue;
        }

        const int64_t input_base =
            ((batch * input_h + in_y) * input_w + in_x) * input_channels
            + input_channel_base;
        const int64_t weight_base =
            (ky * kernel_w + kx) * channels_per_group * output_channels + oc;

        for (int64_t ci = 0; ci < channels_per_group; ++ci) {
          const float xv = x[input_base + ci];
          const float wv = weight[
              weight_base + ci * output_channels];
          acc = fmaf(xv, wv, acc);
        }
      }
    }

    local_min = fminf(local_min, acc + bias[oc]);
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_min = fminf(
        local_min, __shfl_down_sync(0xffffffff, local_min, offset));
  }

  if (lane == 0) {
    out[pos] = tanhf(tanhf(local_min));
  }
}

torch::Tensor fused_conv_post(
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
  TORCH_CHECK(x.dim() == 4, "x must be 4D");
  TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
              "x must be channels-last contiguous");
  TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
              "weight and bias must be contiguous");

  c10::cuda::CUDAGuard device_guard(x.device());

  const int64_t n = x.size(0);
  const int64_t input_channels = x.size(1);
  const int64_t input_h = x.size(2);
  const int64_t input_w = x.size(3);

  // weight is stored as [kernel_h, kernel_w, channels_per_group, output_channels].
  const int64_t kernel_h = weight.size(0);
  const int64_t kernel_w = weight.size(1);
  const int64_t channels_per_group = weight.size(2);
  const int64_t output_channels = weight.size(3);
  const int64_t outputs_per_group = output_channels / groups;

  const int64_t output_h =
      (input_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
  const int64_t output_w =
      (input_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
  const int64_t total = n * output_h * output_w;

  auto out = torch::empty({n, 1, output_h, output_w}, x.options());

  constexpr int threads = 128;  // Four independent warps / output positions.
  const int blocks = static_cast<int>((total + 3) / 4);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  fused_conv_post_kernel<<<blocks, threads, 0, stream>>>(
      x.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      total,
      input_h,
      input_w,
      input_channels,
      output_h,
      output_w,
      output_channels,
      kernel_h,
      kernel_w,
      channels_per_group,
      outputs_per_group,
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
    name="fused_conv_post_online_min",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_conv_post"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

        with torch.no_grad():
            self.conv.weight.data = self.conv.weight.data.contiguous(
                memory_format=torch.channels_last
            )

        # Reorder once to [KH, KW, Cin/groups, Cout], making output channels
        # contiguous for the warp-level fused convolution kernel.
        reordered_weight = (
            self.conv.weight.detach()
            .permute(2, 3, 1, 0)
            .contiguous()
        )
        self.register_buffer("fused_weight", reordered_weight)

        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        stride_h, stride_w = self.conv.stride
        pad_h, pad_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation

        return _fused_ext.fused_conv_post(
            x,
            self.fused_weight,
            self.conv.bias,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            self.conv.groups,
        )
