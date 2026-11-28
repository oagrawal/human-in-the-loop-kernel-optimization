import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ float nan_aware_min(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return CUDART_NAN_F;
    }
    return a < b ? a : b;
}

// A warp computes one output spatial position. Each lane computes one or
// more output channels, then the warp reduces their convolution results.
__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t in_channels,
    int64_t out_channels,
    int64_t height,
    int64_t width,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t total_positions) {

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t position = static_cast<int64_t>(blockIdx.x) * 4 + warp;

    if (position >= total_positions) {
        return;
    }

    const int64_t out_spatial = out_h * out_w;
    const int64_t n = position / out_spatial;
    const int64_t rem = position - n * out_spatial;
    const int64_t oy = rem / out_w;
    const int64_t ox = rem - oy * out_w;

    float local_min = CUDART_INF_F;

    for (int64_t oc = lane; oc < out_channels; oc += 32) {
        float acc = bias[oc];

        for (int64_t ic = 0; ic < in_channels; ++ic) {
            for (int64_t ky = 0; ky < kernel_h; ++ky) {
                const int64_t iy = oy * stride_h - pad_h + ky * dilation_h;
                if (iy < 0 || iy >= height) {
                    continue;
                }

                for (int64_t kx = 0; kx < kernel_w; ++kx) {
                    const int64_t ix = ox * stride_w - pad_w + kx * dilation_w;
                    if (ix < 0 || ix >= width) {
                        continue;
                    }

                    const int64_t input_offset =
                        ((n * in_channels + ic) * height + iy) * width + ix;
                    const int64_t weight_offset =
                        ((oc * in_channels + ic) * kernel_h + ky) * kernel_w + kx;
                    acc = fmaf(input[input_offset], weight[weight_offset], acc);
                }
            }
        }

        if (isnan(acc)) {
            local_min = acc;
        } else if (!isnan(local_min) && acc < local_min) {
            local_min = acc;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, local_min, offset);
        local_min = nan_aware_min(local_min, other);
    }

    if (lane == 0) {
        output[position] = tanhf(tanhf(local_min));
    }
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w) {

    TORCH_CHECK(input.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "input, weight, and bias must be CUDA tensors");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32,
                "input, weight, and bias must be float32");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "input, weight, and bias must be contiguous");
    TORCH_CHECK(input.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected input [N,C,H,W], weight [O,C,KH,KW], and bias [O]");
    TORCH_CHECK(stride_h > 0 && stride_w > 0 &&
                dilation_h > 0 && dilation_w > 0,
                "stride and dilation must be positive");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    TORCH_CHECK(weight.size(1) == in_channels && bias.size(0) == out_channels,
                "weight and bias dimensions do not match input");

    const int64_t out_h =
        (height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int64_t out_w =
        (width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int64_t total_positions = batch * out_h * out_w;

    auto output = torch::empty({batch, 1, out_h, out_w}, input.options());
    if (total_positions == 0) {
        return output;
    }

    const int64_t blocks = (total_positions + 3) / 4;
    fused_conv_min_tanh_kernel<<<
        static_cast<unsigned int>(blocks),
        128,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        height,
        width,
        out_h,
        out_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_conv = load_inline(
    name="fused_conv_min_tanh_operator",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["fused_conv_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_conv.fused_conv_min_tanh_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
        )
