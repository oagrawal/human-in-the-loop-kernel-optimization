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
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_height,
    int kernel_width,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int output_padding_h,
    int output_padding_w)
{
    int total_elements = batch_size * out_channels * height_out * width_out;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Decode indices
        int x = idx % width_out;
        int temp = idx / width_out;
        int y = temp % height_out;
        temp = temp / height_out;
        int c_out = temp % out_channels;
        int n = temp / out_channels;

        float sum = 0.0f;
        for (int c_in = 0; c_in < in_channels; ++c_in) {
            for (int k_h = 0; k_h < kernel_height; ++k_h) {
                for (int k_w = 0; k_w < kernel_width; ++k_w) {
                    int h_in = stride_h * y + k_h * dilation_h - padding_h;
                    int w_in = stride_w * x + k_w * dilation_w - padding_w;

                    if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                        int input_idx = ((n * in_channels + c_in) * height_in + h_in) * width_in + w_in;
                        int weight_idx = ((c_out * in_channels + c_in) * kernel_height + k_h) * kernel_width + k_w;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        if (bias != nullptr) {
            sum += bias[c_out];
        }
        int output_idx = idx;
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    std::vector<int64_t> dilation)
{
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto height_in = input.size(2);
    auto width_in = input.size(3);

    auto out_channels = weight.size(0);
    auto kernel_height = weight.size(2);
    auto kernel_width = weight.size(3);

    auto stride_h = stride[0];
    auto stride_w = stride[1];
    auto padding_h = padding[0];
    auto padding_w = padding[1];
    auto dilation_h = dilation[0];
    auto dilation_w = dilation[1];
    auto output_padding_h = output_padding[0];
    auto output_padding_w = output_padding[1];

    // Calculate output dimensions
    auto height_out = (height_in - 1) * stride_h - 2 * padding_h + dilation_h * (kernel_height - 1) + output_padding_h + 1;
    auto width_out = (width_in - 1) * stride_w - 2 * padding_w + dilation_w * (kernel_width - 1) + output_padding_w + 1;

    auto output = torch::zeros({batch_size, out_channels, height_out, width_out}, input.options());

    const int block_size = 256;
    const int num_blocks = (batch_size * out_channels * height_out * width_out + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        height_out,
        width_out,
        kernel_height,
        kernel_width,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        output_padding_h,
        output_padding_w
    );

    return output;
}
"""

conv_transpose2d_cpp_source = (
    "torch::Tensor conv_transpose2d_cuda("
    "torch::Tensor input, "
    "torch::Tensor weight, "
    "torch::Tensor bias, "
    "std::vector<int64_t> stride, "
    "std::vector<int64_t> padding, "
    "std::vector<int64_t> output_padding, "
    "std::vector<int64_t> dilation"
    ");"
)

# Compile the inline CUDA code
conv_transpose2d = load_inline(
    name="conv_transpose2d",
    cpp_sources=conv_transpose2d_cpp_source,
    cuda_sources=conv_transpose2d_source,
    functions=["conv_transpose2d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Performs a transposed 2D convolution operation with asymmetric input and kernel size.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Tuple of integers representing the kernel size (height, width).
        stride (tuple, optional): Tuple of integers representing the stride of the convolution. Defaults to (1, 1).
        padding (tuple, optional): Tuple of integers representing the padding applied to the input. Defaults to (0, 0).
        output_padding (tuple, optional): Tuple of integers representing the additional size added to one side of the output shape. Defaults to (0, 0).
        dilation (tuple, optional): Tuple of integers representing the spacing between kernel elements. Defaults to (1, 1).
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the transposed 2D convolution.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height_in, width_in).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height_out, width_out).
        """
        stride_list = list(self.stride)
        padding_list = list(self.padding)
        output_padding_list = list(self.output_padding)
        dilation_list = list(self.dilation)
        
        bias_tensor = self.bias if self.bias is not None else torch.empty(0)
        
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.weight,
            bias_tensor,
            stride_list,
            padding_list,
            output_padding_list,
            dilation_list
        )