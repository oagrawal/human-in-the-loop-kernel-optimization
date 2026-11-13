import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for transposed 2D convolution
conv_transpose2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int height_in,
    int width_in,
    int height_out,
    int width_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;

    if (idx >= total_elements) {
        return;
    }

    // Decode coordinates
    int temp = idx;
    int width_out_stride = width_out;
    int height_out_stride = height_out * width_out;
    int out_channels_stride = height_out_stride;
    int batch_stride = out_channels_stride * out_channels;

    int w_idx = temp % width_out_stride;
    temp /= width_out_stride;
    int h_idx = temp % height_out_stride;
    temp /= height_out_stride;
    int c_out_idx = temp % out_channels_stride;
    int b_idx = temp / out_channels_stride;

    // Calculate input channel range based on groups
    int channels_per_group = in_channels / groups;
    int group_idx = c_out_idx / channels_per_group;
    int c_start = group_idx * channels_per_group;
    int c_end = c_start + channels_per_group;

    float sum = 0.0f;

    // Iterate over input channels and kernel dimensions
    for (int c = c_start; c < c_end; ++c) {
        for (int m = 0; m < kernel_size; ++m) {
            for (int n = 0; n < kernel_size; ++n) {
                // Calculate input coordinates
                int h_in = h_idx + m * stride - padding;
                int w_in = w_idx + n * stride - padding;

                // Check bounds
                if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                    // Access input and weight
                    // x layout: [B, C, H, W]
                    // w layout: [C_out, C_in/groups, K, K]
                    float x_val = x[b_idx * in_channels * height_in * width_in + c * height_in * width_in + h_in * width_in + w_in];
                    float w_val = w[c_out_idx * channels_per_group * kernel_size * kernel_size + (c - c_start) * kernel_size * kernel_size + m * kernel_size + n];
                    sum += x_val * w_val;
                }
            }
        }
    }

    // Add bias if present
    if (b != nullptr) {
        sum += b[c_out_idx];
    }

    // Write output
    out[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    // Check input dimensions
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(b.numel() == 0 || b.is_cuda(), "b must be a CUDA tensor or empty");
    TORCH_CHECK(x.dim() == 4, "x must be 4D");
    TORCH_CHECK(w.dim() == 4, "w must be 4D");

    int batch_size = x.size(0);
    int in_channels = x.size(1);
    int height_in = x.size(2);
    int width_in = x.size(3);

    int out_channels = w.size(0);
    int kernel_size = w.size(2); // Assuming square kernel

    // Calculate output dimensions
    int height_out = (height_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    int width_out = (width_in - 1) * stride - 2 * padding + kernel_size + output_padding;

    // Allocate output tensor
    auto out = torch::zeros({batch_size, out_channels, height_out, width_out}, x.options());

    // Launch kernel
    int total_elements = batch_size * out_channels * height_out * width_out;
    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.numel() > 0 ? b.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        height_in,
        width_in,
        height_out,
        width_out
    );

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        AT_ERROR("CUDA error: ", cudaGetErrorString(err));
    }

    return out;
}
"""

conv_transpose2d_cpp_source = (
    "torch::Tensor conv_transpose2d_cuda("
    "torch::Tensor x, torch::Tensor w, torch::Tensor b, "
    "int stride, int padding, int output_padding, int groups"
    ");"
)

# Compile the inline CUDA code for transposed 2D convolution
conv_transpose2d = load_inline(
    name="conv_transpose2d",
    cpp_sources=conv_transpose2d_cpp_source,
    cuda_sources=conv_transpose2d_source,
    functions=["conv_transpose2d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

        # Initialize weights and bias similar to nn.ConvTranspose2d
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights using Kaiming uniform as per nn.ConvTranspose2d
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.weight,
            self.bias if self.bias is not None else torch.empty(0),
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )

import math