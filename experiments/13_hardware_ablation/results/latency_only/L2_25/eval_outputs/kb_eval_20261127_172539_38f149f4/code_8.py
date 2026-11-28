import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_conv_cpp = r"""
torch::Tensor fused_conv_channel_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_fused_conv_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void tiled_conv_channel_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_positions,
    int channels_in,
    int channels_out,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int out_h,
    int out_w) {
    constexpr int CHANNEL_TILE = 4;

    const int64_t position =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position >= total_positions) {
        return;
    }

    const int64_t out_spatial = static_cast<int64_t>(out_h) * out_w;
    const int64_t batch_idx = position / out_spatial;
    const int64_t spatial_idx = position - batch_idx * out_spatial;
    const int out_y = static_cast<int>(spatial_idx / out_w);
    const int out_x = static_cast<int>(spatial_idx - static_cast<int64_t>(out_y) * out_w);

    const int64_t input_batch_base =
        batch_idx * static_cast<int64_t>(channels_in) * height * width;
    const int64_t input_spatial_base =
        static_cast<int64_t>(out_y) * width + out_x;
    const int64_t kernel_area = static_cast<int64_t>(kernel_h) * kernel_w;

    float minimum = 0.0f;
    bool have_value = false;

    // Each CTA processes a contiguous tile of output positions. For each
    // position, a small output-channel tile reuses each input value.
    for (int channel_base = 0; channel_base < channels_out;
         channel_base += CHANNEL_TILE) {
        const int oc0 = channel_base;
        const int oc1 = channel_base + 1;
        const int oc2 = channel_base + 2;
        const int oc3 = channel_base + 3;

        float acc0 = oc0 < channels_out ? bias[oc0] : 0.0f;
        float acc1 = oc1 < channels_out ? bias[oc1] : 0.0f;
        float acc2 = oc2 < channels_out ? bias[oc2] : 0.0f;
        float acc3 = oc3 < channels_out ? bias[oc3] : 0.0f;

        const float* w0 = weight + static_cast<int64_t>(oc0) * channels_in * kernel_area;
        const float* w1 = weight + static_cast<int64_t>(oc1) * channels_in * kernel_area;
        const float* w2 = weight + static_cast<int64_t>(oc2) * channels_in * kernel_area;
        const float* w3 = weight + static_cast<int64_t>(oc3) * channels_in * kernel_area;

        for (int ic = 0; ic < channels_in; ++ic) {
            const int64_t input_channel_base =
                input_batch_base + static_cast<int64_t>(ic) * height * width;
            const int64_t weight_channel_offset =
                static_cast<int64_t>(ic) * kernel_area;

            for (int ky = 0; ky < kernel_h; ++ky) {
                const float* input_row =
                    input + input_channel_base +
                    input_spatial_base + static_cast<int64_t>(ky) * width;
                const int64_t weight_row_offset =
                    weight_channel_offset + static_cast<int64_t>(ky) * kernel_w;

                for (int kx = 0; kx < kernel_w; ++kx) {
                    const float value = input_row[kx];
                    const int64_t k = weight_row_offset + kx;

                    acc0 = fmaf(value, w0[k], acc0);
                    if (oc1 < channels_out) acc1 = fmaf(value, w1[k], acc1);
                    if (oc2 < channels_out) acc2 = fmaf(value, w2[k], acc2);
                    if (oc3 < channels_out) acc3 = fmaf(value, w3[k], acc3);
                }
            }
        }

        const int valid_channels =
            min(CHANNEL_TILE, channels_out - channel_base);
        for (int i = 0; i < valid_channels; ++i) {
            const float value =
                i == 0 ? acc0 : (i == 1 ? acc1 : (i == 2 ? acc2 : acc3));

            if (!have_value) {
                minimum = value;
                have_value = true;
            } else if (isnan(value)) {
                minimum = value;
            } else if (!isnan(minimum) && value < minimum) {
                minimum = value;
            }
        }
    }

    output[position] = tanhf(tanhf(minimum));
}

torch::Tensor fused_conv_channel_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");
    TORCH_CHECK(weight.is_cuda() && bias.is_cuda(), "parameters must be CUDA tensors");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32, "weight must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
                "parameters must be contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels_in = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int channels_out = static_cast<int>(weight.size(0));
    const int kernel_h = static_cast<int>(weight.size(2));
    const int kernel_w = static_cast<int>(weight.size(3));
    const int out_h = height - kernel_h + 1;
    const int out_w = width - kernel_w + 1;

    TORCH_CHECK(out_h > 0 && out_w > 0, "kernel size exceeds input size");

    const int64_t total_positions =
        batch * static_cast<int64_t>(out_h) * out_w;
    auto output = torch::empty({batch, 1, out_h, out_w}, input.options());

    if (total_positions == 0) {
        return output;
    }

    constexpr int threads = 128;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    tiled_conv_channel_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total_positions,
        channels_in,
        channels_out,
        height,
        width,
        kernel_h,
        kernel_w,
        out_h,
        out_w);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_conv = load_inline(
    name="tiled_fused_conv_channel_min_tanh",
    cpp_sources=_fused_conv_cpp,
    cuda_sources=_fused_conv_cuda,
    functions=["fused_conv_channel_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        # Keep the standard Conv2d parameters and initialization.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = x.contiguous()
        return _fused_conv.fused_conv_channel_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias
        )
