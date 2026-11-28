import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel source code for fusing bias addition, input addition, and hardswish.
# The operation is: output = (conv_out + bias + add_input) * hardswish(conv_out + bias + add_input)
# This reduces global memory reads/writes by merging multiple operations into one kernel.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fuse_add_hardswish_kernel(const float* __restrict__ conv_out,
                                         const float* __restrict__ add_input,
                                         const float* __restrict__ bias,
                                         float* __restrict__ output,
                                         int out_channels,
                                         int spatial_dim,
                                         int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Calculate channel index:
        // Tensor layout (N, C, D, H, W) -> flattened idx = n * (C * spatial_dim) + c * spatial_dim + spatial_idx
        // Therefore c = (idx / spatial_dim) % out_channels
        int c = (idx / spatial_dim) % out_channels;
        
        // Fused operation: conv_out + bias + add_input
        float val = conv_out[idx] + bias[c] + add_input[idx];
        
        // Hardswish definition: x * ReLU6(x + 3) / 6
        // ReLU6(x) = min(max(x, 0), 6)
        // Here we are computing: val * Hardswish(val) = val * (val * ReLU6(val + 3) / 6)
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        output[idx] = val * val * (relu6 / 6.0f);
    }
}

void fuse_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor bias, torch::Tensor output) {
    int num_elements = conv_out.numel();
    int out_channels = bias.numel();
    
    // Calculate spatial_dim dynamically from the input shape
    // Assuming conv_out is (N, C, D, H, W) or (N, C, D, H, W, ...), spatial_dim is product of dimensions after C
    int spatial_dim = 1;
    for (int i = 2; i < conv_out.dim(); ++i) {
        spatial_dim *= conv_out.size(i);
    }
    
    const int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    
    fuse_add_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_channels,
        spatial_dim,
        num_elements
    );
}
"""

# C++ wrapper definition for the CUDA kernel
cpp_source = "void fuse_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor bias, torch::Tensor output);"

# JIT compile the CUDA code
fuse_module = load_inline(
    name='fuse_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fuse_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds a bias and an input tensor, 
    and applies HardSwish activation, all fused into a single optimized CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # ConvTranspose3d layer with bias=False to handle bias addition in our custom kernel
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=False
        )
        # bias_shape provided, e.g., (1, out_channels, 1, 1, 1) or similar.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added, of shape (batch_size, out_channels, D_out, H_out, W_out).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        """
        # Apply conv transpose
        x = self.conv_transpose(x)
        
        # Ensure inputs are contiguous for efficient kernel memory access
        x = x.contiguous()
        add_input = add_input.contiguous()
        # Ensure bias is 1D and contiguous for predictable indexing in kernel
        bias = self.bias.view(-1).contiguous()
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Apply fused CUDA kernel (conv_out + bias + add_input + hardswish)
        fuse_module.fuse_add_hardswish_cuda(x, add_input, bias, output)
        
        return output
