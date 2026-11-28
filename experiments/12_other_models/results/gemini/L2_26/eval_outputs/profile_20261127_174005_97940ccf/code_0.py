import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for the fused operation:
# Fusing Bias Addition, Residual Addition, and HardSwish Activation.
# The operation performed is: output = (conv_out + bias + add_input) * Hardswish(conv_out + bias + add_input)
# This reduces memory overhead by performing all operations in a single kernel pass.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fuse_bias_add_hardswish_kernel(const float* __restrict__ conv_out,
                                              const float* __restrict__ bias,
                                              const float* __restrict__ add_input,
                                              float* __restrict__ output,
                                              int num_elements,
                                              int C,
                                              int spatial_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Calculate channel index for bias in NCDHW layout
        // idx / spatial_dim gives the flattened index of (n * C + c)
        // % C gives the channel index c
        int c = (idx / spatial_dim) % C;
        
        // Compute input: (conv_out + bias + add_input)
        float val = conv_out[idx] + bias[c] + add_input[idx];
        
        // Hardswish definition: x * ReLU6(x + 3) / 6
        // ReLU6(x) = min(max(x + 3, 0), 6)
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        
        // The original operation is (val) * hardswish(val)
        // output = val * (val * relu6 / 6.0f)
        output[idx] = val * val * (relu6 / 6.0f);
    }
}

void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input, torch::Tensor output) {
    int num_elements = conv_out.numel();
    int C = conv_out.size(1);
    
    // Calculate spatial_dim: D * H * W
    // ConvTranspose3d output is N, C, D, H, W
    int spatial_dim = 1;
    for (int i = 2; i < conv_out.dim(); ++i) {
        spatial_dim *= conv_out.size(i);
    }
    
    const int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    
    fuse_bias_add_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        C,
        spatial_dim
    );
}
"""

cpp_source = "void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input, torch::Tensor output);"

# JIT compile the CUDA code
# Using -O3 and --use_fast_math for maximum performance in math operations
fuse_module = load_inline(
    name='fuse_bias_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fuse_bias_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # ConvTranspose3d layer: bias=True to initialize weights and bias,
        # then we detach bias to handle it manually in our fused kernel.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=True 
        )
        # Move bias to a parameter and disable bias in the convolution module
        # This allows us to fuse the bias add with the activation/residual add.
        self.bias = nn.Parameter(self.conv_transpose.bias.data)
        self.conv_transpose.bias = None

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added, of shape (batch_size, out_channels, D_out, H_out, W_out).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        """
        # Apply conv transpose (without automatic bias addition)
        x = self.conv_transpose(x)
        
        # Ensure inputs are contiguous for efficient kernel memory access
        x = x.contiguous()
        add_input = add_input.contiguous()
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Apply fused CUDA kernel (bias + add + hardswish)
        fuse_module.fuse_bias_add_hardswish_cuda(x, self.bias, add_input, output)
        
        return output
