import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel source code for fusing add, bias, and hardswish operations.
# The operation: output = (conv_out + add_input + bias) * hardswish(conv_out + add_input + bias)
# This reduces the number of kernels by fusing the bias addition into the existing kernel.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fuse_bias_add_hardswish_kernel(const float* __restrict__ conv_out,
                                              const float* __restrict__ add_input,
                                              const float* __restrict__ bias,
                                              float* __restrict__ output,
                                              int num_elements,
                                              int out_channels,
                                              int spatial_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Calculate channel index for broadcasting bias
        // Index mapping: (n, c, spatial_pos) -> n * (C * spatial_size) + c * spatial_size + spatial_pos
        // idx / spatial_size gives (n * C + c)
        // (idx / spatial_size) % out_channels gives c
        int c = (idx / spatial_size) % out_channels;
        
        float val = conv_out[idx] + add_input[idx] + bias[c];
        
        // Hardswish definition: val * (val * ReLU6(val + 3) / 6.0)
        // ReLU6(x) = min(max(x, 0), 6)
        // Simplified: val * min(max(val + 3, 0), 6) / 6
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        output[idx] = val * (val * relu6 / 6.0f);
    }
}

void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, 
                                  torch::Tensor add_input, 
                                  torch::Tensor bias, 
                                  torch::Tensor output, 
                                  int out_channels, 
                                  int spatial_size) {
    int num_elements = conv_out.numel();
    const int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    
    fuse_bias_add_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_channels,
        spatial_size
    );
}
"""

# C++ wrapper definition for the CUDA kernel
cpp_source = """
void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, 
                                  torch::Tensor add_input, 
                                  torch::Tensor bias, 
                                  torch::Tensor output, 
                                  int out_channels, 
                                  int spatial_size);
"""

# JIT compile the CUDA code
fuse_module = load_inline(
    name='fuse_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fuse_bias_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, adds bias, 
    and applies HardSwish activation, all within an optimized, fused CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # ConvTranspose3d layer with bias=False to fuse the addition in the custom kernel
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=False
        )
        # Manually manage bias - ensure it's registered as a parameter
        # Initialize with random values as per original architecture requirements
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.out_channels = out_channels

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        """
        # Apply conv transpose
        x = self.conv_transpose(x)
        
        # Calculate spatial size (D * H * W) for bias broadcasting
        spatial_size = x.shape[2] * x.shape[3] * x.shape[4]
        
        # Ensure inputs are contiguous for efficient kernel memory access
        x = x.contiguous()
        add_input = add_input.contiguous()
        
        # Ensure bias is contiguous and flattened to [C]
        bias_flat = self.bias.view(-1).contiguous()
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Apply fused CUDA kernel (add + bias + hardswish)
        fuse_module.fuse_bias_add_hardswish_cuda(x, add_input, bias_flat, output, self.out_channels, spatial_size)
        
        return output
