import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_cpp = r"""
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_fused_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_positions,
    int64_t spatial_size,
    int64_t in_height,
    int64_t in_width,
    int in_channels,
    int out_channels,
    int kernel_height,
    int kernel_width,
    int out_width,
    bool has_bias) {

    // Four warps per block; each warp computes one output position.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pos = static_cast<int64_t>(blockIdx.x) * 4 + warp;

    float local_min = INFINITY;
    int local_nan = 0;

    if (pos < total_positions) {
        const int64_t n = pos / spatial_size;
        const int64_t spatial_idx = pos % spatial_size;
        const int out_y = static_cast<int>(spatial_idx / out_width);
        const int out_x = static_cast<int>(spatial_idx % out_width);

        // Each lane computes one or more output channels.
        for (int oc = lane; oc < out_channels; oc += 32) {
            float acc = has_bias ? bias[oc] : 0.0f;

            for (int ic = 0; ic < in_channels; ++ic) {
                for (int ky = 0; ky < kernel_height; ++ky) {
                    const int64_t input_row =
                        ((n * in_channels + ic) * in_height + out_y + ky)
                            * in_width + out_x;
                    const int64_t weight_row =
                        (static_cast<int64_t>(oc) * in_channels + ic)
                            * kernel_height * kernel_width
                        + static_cast<int64_t>(ky) * kernel_width;

                    for (int kx = 0; kx < kernel_width; ++kx) {
                        acc = fmaf(
                            input[input_row + kx],
                            weight[weight_row + kx],
                            acc);
                    }
                }
            }

            if (isnan(acc)) {
                local_nan = 1;
            } else if (acc < local_min) {
                local_min = acc;
            }
        }
    }

    // Reduce the minimum across the warp, while explicitly propagating NaNs.
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        local_nan |= other_nan;
    }

    if (lane == 0 && pos < total_positions) {
        const float value = local_nan ? nanf("") : local_min;
        output[pos] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(input.device() == weight.device(),
                "input and weight must be on the same device");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(weight.scalar_type() == torch::kFloat32,
                "weight must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");
    TORCH_CHECK(weight.dim() == 4, "weight must have shape [O, I, KH, KW]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(bias.is_cuda() && bias.device() == input.device(),
                "bias must be on the input CUDA device");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32,
                "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int in_channels = static_cast<int>(input.size(1));
    const int64_t in_height = input.size(2);
    const int64_t in_width = input.size(3);

    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel_height = static_cast<int>(weight.size(2));
    const int kernel_width = static_cast<int>(weight.size(3));

    TORCH_CHECK(weight.size(1) == in_channels,
                "weight input channels must match input channels");

    const int64_t out_height = in_height - kernel_height + 1;
    const int64_t out_width = in_width - kernel_width + 1;
    TORCH_CHECK(out_height > 0 && out_width > 0,
                "kernel must fit inside the input");

    const int64_t spatial_size = out_height * out_width;
    const int64_t total_positions = batch * spatial_size;

    auto output = torch::empty(
        {batch, 1, out_height, out_width}, input.options());

    if (total_positions == 0) {
        return output;
    }

    const bool has_bias = bias.numel() != 0;
    const float* bias_ptr = has_bias ? bias.data_ptr<float>() : nullptr;

    constexpr int threads = 128;
    const int blocks = static_cast<int>((total_positions + 3) / 4);

    fused_conv_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        output.data_ptr<float>(),
        total_positions,
        spatial_size,
        in_height,
        in_width,
        in_channels,
        out_channels,
        kernel_height,
        kernel_width,
        static_cast<int>(out_width),
        has_bias);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_fused_module = load_inline(
    name="fused_conv_min_tanh_module",
    cpp_sources=_fused_cpp,
    cuda_sources=_fused_cuda,
    functions=["fused_conv_min_tanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        # Conv2d defaults: stride=1, padding=0, dilation=1, groups=1.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.register_buffer("_empty_bias", torch.empty(0))

    def forward(self, x):
        bias = self.conv.bias if self.conv.bias is not None else self._empty_bias
        return _fused_module.fused_conv_min_tanh_cuda(
            x.contiguous(),
            self.conv.weight,
            bias,
        )
