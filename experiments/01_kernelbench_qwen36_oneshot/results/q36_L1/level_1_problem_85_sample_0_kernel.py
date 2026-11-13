import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for depthwise 2D convolution
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int kernel_height,
    int kernel_width,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    bool has_bias) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * in_channels * height * width;
    
    if (idx < total_elements) {
        int w = idx % width;
        int h = (idx / width) % height;
        int c = (idx / (width * height)) % in_channels;
        int n = idx / (width * height * in_channels);
        
        float sum = 0.0f;
        
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int ih = h * stride_h - padding_h + dilation_h * kh;
                int iw = w * stride_w - padding_w + dilation_w * kw;
                
                if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                    int input_idx = (n * in_channels + c) * height * width + ih * width + iw;
                    int weight_idx = c * kernel_height * kernel_width + kh * kernel_width + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
        
        if (has_bias) {
            sum += bias[c];
        }
        
        output[idx] = sum;
    }
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w) {
    
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    
    // Weight shape: (out_channels, in_channels/groups, kernel_height, kernel_width)
    // For depthwise convolution with groups=in_channels, shape is (in_channels, 1, kernel_height, kernel_width)
    auto kernel_height = weight.size(2);
    auto kernel_width = weight.size(3);
    
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    int total_elements = batch_size * in_channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    bool has_bias = bias.numel() > 0;
    
    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        has_bias ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        kernel_height,
        kernel_width,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        has_bias
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);"

# Compile the inline CUDA code for depthwise convolution
depthwise_conv2d = load_inline(
    name="depthwise_conv2d",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["depthwise_conv2d_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Use nn.Conv2d to properly initialize weights and bias
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size_h, kernel_size_w), 
                                stride=(stride_h, stride_w), padding=(padding_h, padding_w), 
                                dilation=(dilation_h, dilation_w), groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure tensors are on the same device as input
        weight = self.conv2d.weight.to(x.device)
        bias = self.conv2d.bias.to(x.device) if self.conv2d.bias is not None else torch.empty(0, device=x.device)
        
        return depthwise_conv2d.depthwise_conv2d_cuda(
            x, weight, bias,
            self.conv2d.stride[0], self.conv2d.stride[1],
            self.conv2d.padding[0], self.conv2d.padding[1],
            self.conv2d.dilation[0], self.conv2d.dilation[1]
        )