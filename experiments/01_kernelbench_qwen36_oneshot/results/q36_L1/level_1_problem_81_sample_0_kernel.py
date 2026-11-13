import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for 2D Transposed Convolution
conv_transpose2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_channels * height_out * width_out;
    
    if (idx >= total) return;
    
    // Decode index to (n, c_out, h, w)
    int w_idx = idx % width_out;
    int h_idx = (idx / width_out) % height_out;
    int c_out_idx = (idx / (width_out * height_out)) % out_channels;
    int n_idx = idx / (width_out * height_out * out_channels);
    
    float sum = 0.0f;
    
    // Iterate over input channels and kernel dimensions
    // Optimizations: 
    // 1. Loop unrolling for small kernel sizes (handled by compiler usually, but explicit pragma helps)
    // 2. Register caching for weights if possible (simplified here)
    
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                // Calculate input coordinates based on transpose convolution formula
                int h_in = h_idx * stride - padding - kh * dilation;
                int w_in = w_idx * stride - padding - kw * dilation;
                
                // Check bounds
                if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                    // Calculate indices
                    // X shape: (N, C_in, H, W) -> stride: C_in*H*W, H*W, W, 1
                    // W shape: (C_in, C_out, K, K) -> stride: C_out*K*K, K*K, K, 1
                    
                    float x_val = x[n_idx * in_channels * height_in * width_in + 
                                   c_in * height_in * width_in + 
                                   h_in * width_in + w_in];
                    float w_val = w[c_in * out_channels * kernel_size * kernel_size + 
                                   c_out_idx * kernel_size * kernel_size + 
                                   kh * kernel_size + kw];
                    
                    sum += x_val * w_val;
                }
            }
        }
    }
    
    if (bias) {
        sum += bias[c_out_idx];
    }
    
    out[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    auto batch_size = x.size(0);
    auto height_in = x.size(2);
    auto width_in = x.size(3);
    
    // Calculate output dimensions
    auto height_out = (height_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
    auto width_out = (width_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
    
    auto out = torch::zeros({batch_size, out_channels, height_out, width_out}, x.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_channels * height_out * width_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;
    
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        bias_ptr,
        out.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        height_out,
        width_out,
        kernel_size,
        stride,
        padding,
        dilation
    );
    
    return out;
}
"""

conv_transpose2d_cpp_source = (
    "torch::Tensor conv_transpose2d_cuda("
    "torch::Tensor x,"
    "torch::Tensor w,"
    "torch::Tensor bias,"
    "int in_channels,"
    "int out_channels,"
    "int kernel_size,"
    "int stride,"
    "int padding,"
    "int dilation"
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
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        
        # Initialize weights and bias similar to nn.ConvTranspose2d
        # Weight shape: (in_channels, out_channels, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias = None
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias_tensor = self.bias if self.bias is not None else torch.empty(0, device=x.device)
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.weight,
            bias_tensor,
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )