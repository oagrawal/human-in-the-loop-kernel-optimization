import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv_post = load_inline(
    name="fused_conv_min_tanh_warp_v1",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output,
    int64_t out_h,
    int64_t out_w);

torch::Tensor fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    const int64_t n = input.size(0);
    const int64_t h = input.size(2);
    const int64_t w = input.size(3);
    const int64_t kh = weight.size(2);
    const int64_t kw = weight.size(3);
    const int64_t out_h = h - kh + 1;
    const int64_t out_w = w - kw + 1;

    auto output = torch::empty({n, 1, out_h, out_w}, input.options());
    launch_fused_conv_min_tanh(
        input, weight, bias, output, out_h, out_w);
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math.h>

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
    int64_t kh,
    int64_t kw,
    int64_t out_h,
    int64_t out_w,
    int64_t in_stride_n,
    int64_t in_stride_c,
    int64_t in_stride_h,
    int64_t in_stride_w,
    int64_t weight_stride_o,
    int64_t weight_stride_i,
    int64_t weight_stride_h,
    int64_t weight_stride_w) {
    // One warp handles one output pixel; lanes compute separate channels.
    const int lane = threadIdx.x & 31;
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) +
        (threadIdx.x >> 5);

    if (warp_id >= total_pixels) {
        return;
    }

    const int64_t out_plane = out_h * out_w;
    const int64_t batch = warp_id / out_plane;
    const int64_t pixel = warp_id - batch * out_plane;
    const int64_t oy = pixel / out_w;
    const int64_t ox = pixel - oy * out_w;

    float local_min = INFINITY;
    bool local_nan = false;

    for (int64_t oc = lane; oc < out_channels; oc += 32) {
        float value = 0.0f;

        for (int64_t ic = 0; ic < in_channels; ++ic) {
            for (int64_t ky = 0; ky < kh; ++ky) {
                const int64_t input_row =
                    batch * in_stride_n + ic * in_stride_c +
                    (oy + ky) * in_stride_h + ox * in_stride_w;
                const int64_t weight_row =
                    oc * weight_stride_o + ic * weight_stride_i +
                    ky * weight_stride_h;

                for (int64_t kx = 0; kx < kw; ++kx) {
                    const float x = input[input_row + kx * in_stride_w];
                    const float w = weight[weight_row + kx * weight_stride_w];
                    value = fmaf(x, w, value);
                }
            }
        }

        value += bias[oc];
        if (isnan(value)) {
            local_min = value;
            local_nan = true;
        } else if (!local_nan && value < local_min) {
            local_min = value;
        }
    }

    // Reduce channel minima and propagate NaNs across the warp.
    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan ? 1 : 0, offset);
        if (other_nan) {
            if (!local_nan) {
                local_min = other_min;
            }
            local_nan = true;
        } else if (!local_nan && other_min < local_min) {
            local_min = other_min;
        }
    }

    if (lane == 0) {
        output[warp_id] = tanhf(tanhf(local_min));
    }
}

void launch_fused_conv_min_tanh(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor output,
    int64_t out_h,
    int64_t out_w) {
    const int64_t total_pixels = input.size(0) * out_h * out_w;

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    fused_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        input.size(1),
        weight.size(0),
        input.size(2),
        input.size(3),
        weight.size(2),
        weight.size(3),
        out_h,
        out_w,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        weight.stride(3));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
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
        return _fused_conv_post.fused_conv_min_tanh(
            x, self.conv.weight, self.conv.bias
        )
