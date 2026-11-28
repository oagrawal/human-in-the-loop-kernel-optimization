import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv = load_inline(
    name="fused_conv_min_tanh_inline",
    cpp_sources=r"""
#include <torch/extension.h>
#include <cstdint>

void launch_fused_conv_min_tanh(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int64_t batch_size,
    int64_t in_channels,
    int64_t out_channels,
    int64_t height,
    int64_t width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t out_height,
    int64_t out_width);

torch::Tensor fused_conv_post(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    const int64_t n = input.size(0);
    const int64_t in_channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t out_channels = weight.size(0);
    const int64_t kernel_h = weight.size(2);
    const int64_t kernel_w = weight.size(3);

    const int64_t out_height = height - kernel_h + 1;
    const int64_t out_width = width - kernel_w + 1;

    auto output = torch::empty({n, 1, out_height, out_width}, input.options());

    launch_fused_conv_min_tanh(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        in_channels,
        out_channels,
        height,
        width,
        kernel_h,
        kernel_w,
        out_height,
        out_width);

    return output;
}
""",
    cuda_sources=r"""
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int64_t in_channels,
    int64_t out_channels,
    int64_t height,
    int64_t width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t out_width,
    int64_t out_height) {

    // One warp computes all output channels for one spatial pixel.
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel_index =
        static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    if (pixel_index >= total_pixels) {
        return;
    }

    const int64_t plane_size = out_height * out_width;
    const int64_t batch = pixel_index / plane_size;
    const int64_t pixel = pixel_index - batch * plane_size;
    const int64_t out_y = pixel / out_width;
    const int64_t out_x = pixel - out_y * out_width;

    float local_min = CUDART_INF_F;
    int local_nan = 0;

    for (int64_t oc = lane; oc < out_channels; oc += 32) {
        float sum = bias[oc];

        for (int64_t ic = 0; ic < in_channels; ++ic) {
            for (int64_t ky = 0; ky < kernel_h; ++ky) {
                for (int64_t kx = 0; kx < kernel_w; ++kx) {
                    const int64_t input_offset =
                        ((batch * in_channels + ic) * height + out_y + ky)
                            * width + out_x + kx;
                    const int64_t weight_offset =
                        ((oc * in_channels + ic) * kernel_h + ky)
                            * kernel_w + kx;
                    sum = fmaf(input[input_offset], weight[weight_offset], sum);
                }
            }
        }

        if (isnan(sum)) {
            local_nan = 1;
        } else if (sum < local_min) {
            local_min = sum;
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);
        local_min = fminf(local_min, other_min);
        local_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = local_nan ? CUDART_NAN_F : local_min;
        output[batch * plane_size + pixel] = tanhf(tanhf(minimum));
    }
}

void launch_fused_conv_min_tanh(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int64_t batch_size,
    int64_t in_channels,
    int64_t out_channels,
    int64_t height,
    int64_t width,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t out_height,
    int64_t out_width) {

    const int64_t total_pixels = batch_size * out_height * out_width;
    constexpr int threads = 128;
    const int blocks = static_cast<int>((total_pixels + 3) / 4);

    fused_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input,
        weight,
        bias,
        output,
        total_pixels,
        in_channels,
        out_channels,
        height,
        width,
        kernel_h,
        kernel_w,
        out_width,
        out_height);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_conv_post"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_conv.fused_conv_post(
            x.contiguous(),
            self.conv.weight,
            self.conv.bias,
        )
