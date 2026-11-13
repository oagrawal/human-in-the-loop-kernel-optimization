import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

custom_conv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* __restrict__ input,
                              const float* __restrict__ weight,
                              const float* __restrict__ bias,
                              float* __restrict__ output,
                              int batch_size, int in_channels, int out_channels,
                              int height, int width,
                              int kernel_h, int kernel_w,
                              int stride_h, int stride_w,
                              int padding_h, int padding_w,
                              int dilation_h, int dilation_w,
                              int groups,
                              int height_out, int width_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;
    if (idx >= total_elements) return;

    int w_out = idx % width_out;
    int rem = idx / width_out;
    int h_out = rem % height_out;
    rem = rem / height_out;
    int c_out = rem % out_channels;
    int n = rem / out_channels;

    float sum = 0.0f;
    int channels_per_group = in_channels / groups;
    int group = c_out / groups;
    int group_start = group * channels_per_group;

    for (int c_in = 0; c_in < channels_per_group; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int h_in = h_out * stride_h + kh * dilation_h - padding_h;
                int w_in = w_out * stride_w + kw * dilation_w - padding_w;
                if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                    int in_idx = ((n * in_channels + group_start + c_in) * height + h_in) * width + w_in;
                    int w_idx = ((c_out * channels_per_group + group_start + c_in) * kernel_h + kh) * kernel_w + kw;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
    }
    if (bias != nullptr) {
        sum += bias[c_out];
    }
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride_h, int stride_w,
                          int padding_h, int padding_w,
                          int dilation_h, int dilation_w,
                          int groups, bool has_bias) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int height_out = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int width_out = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * height_out * width_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias_ptr, output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        height, width,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        height_out, width_out
    );

    return output;
}
"""

custom_conv_cpp = "torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int, int, int, int, int, int, int, bool);"

custom_conv = load_inline(
    name="custom_conv",
    cpp_sources=custom_conv_cpp,
    cuda_sources=custom_conv_source,
    functions=["conv2d_cuda"],
    verbose=False,
    extra_cflags=["-std=c++14", "-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    """
    Optimized 2D convolution using a custom inline CUDA operator.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias if self.has_bias else torch.empty(0, device=x.device, dtype=x.dtype)
        return custom_conv.conv2d_cuda(x, weight, bias,
                                       self.stride[0], self.stride[1],
                                       self.padding[0], self.padding[1],
                                       self.dilation[0], self.dilation[1],
                                       self.groups, self.has_bias)