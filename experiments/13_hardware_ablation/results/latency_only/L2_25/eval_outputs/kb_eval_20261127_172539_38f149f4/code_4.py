import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv = load_inline(
    name="fused_conv_min_tanh_inline",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output);

torch::Tensor fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    auto x = input.contiguous();
    auto w = weight.contiguous();
    auto b = bias.contiguous();

    const int64_t n = x.size(0);
    const int64_t out_h = x.size(2) - w.size(2) + 1;
    const int64_t out_w = x.size(3) - w.size(3) + 1;
    auto output = torch::empty({n, 1, out_h, out_w}, x.options());

    launch_fused_conv_min_tanh(x, w, b, output);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int64_t in_channels,
    int64_t out_channels,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    int64_t kernel_h,
    int64_t kernel_w) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * 4 + warp;

    // Each warp handles one output pixel.
    if (pixel >= total_pixels) {
        return;
    }

    const int64_t out_plane = out_h * out_w;
    const int64_t batch = pixel / out_plane;
    const int64_t spatial = pixel - batch * out_plane;
    const int64_t oy = spatial / out_w;
    const int64_t ox = spatial - oy * out_w;
    const int64_t in_plane = in_h * in_w;

    float local_min = CUDART_INF_F;
    int local_nan = 0;

    // Each lane computes output channels separated by a warp width.
    for (int64_t oc = lane; oc < out_channels; oc += 32) {
        float acc = bias[oc];

        for (int64_t ic = 0; ic < in_channels; ++ic) {
            for (int64_t ky = 0; ky < kernel_h; ++ky) {
                const int64_t iy = oy + ky;
                for (int64_t kx = 0; kx < kernel_w; ++kx) {
                    const int64_t ix = ox + kx;
                    const int64_t input_index =
                        batch * in_channels * in_plane
                        + ic * in_plane
                        + iy * in_w
                        + ix;
                    const int64_t weight_index =
                        oc * in_channels * kernel_h * kernel_w
                        + ic * kernel_h * kernel_w
                        + ky * kernel_w
                        + kx;
                    acc = fmaf(input[input_index], weight[weight_index], acc);
                }
            }
        }

        if (isnan(acc)) {
            local_nan = 1;
        } else {
            local_min = fminf(local_min, acc);
        }
    }

    // Reduce the channel minimum and propagate NaNs across the warp.
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);
        local_min = fminf(local_min, other_min);
        local_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = local_nan ? nanf("") : local_min;
        output[pixel] = tanhf(tanhf(minimum));
    }
}

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output) {
    const int64_t n = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t in_h = input.size(2);
    const int64_t in_w = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);
    const int64_t out_h = output.size(2);
    const int64_t out_w = output.size(3);
    const int64_t total_pixels = n * out_h * out_w;

    if (total_pixels == 0) {
        return;
    }

    constexpr int threads = 128;  // Four warps, one pixel per warp.
    const int blocks = static_cast<int>((total_pixels + 3) / 4);

    fused_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        in_channels,
        out_channels,
        in_h,
        in_w,
        out_h,
        out_w,
        kernel_h,
        kernel_w);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_conv_min_tanh"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_conv.fused_conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
