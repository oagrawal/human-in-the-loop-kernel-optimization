import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import os

# Define the CUDA source code for the fused kernel.
# Fusing the addition and the HardSwish operation into a single CUDA kernel
# reduces the number of memory passes from 3 (x+add_input, relu, mul) to 1.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// CUDA kernel to perform element-wise addition and HardSwish in one pass
// HardSwish(x) = x * min(max(0, x + 3), 6) / 6
// We are computing: x * HardSwish(x) = x * (x * min(max(0, x + 3), 6) / 6)
// which simplifies to: (x^2) * min(max(0, x + 3), 6) / 6
__global__ void fused_add_hardswish_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Calculate the intermediate sum
        float val = x[idx] + add_input[idx];
        
        // Calculate ReLU6(val + 3)
        // ReLU6(x) = min(max(0, x), 6)
        float relu6 = fminf(fmaxf(0.0f, val + 3.0f), 6.0f);
        
        // Final fused operation
        output[idx] = val * val * relu6 / 6.0f;
    }
}

torch::Tensor fused_add_hardswish(torch::Tensor x, torch::Tensor add_input) {
    auto output = torch::empty_like(x);
    int num_elements = x.numel();
    
    // Launch configuration
    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    
    fused_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

# Define the C++ binding for the CUDA kernel
cpp_source = "torch::Tensor fused_add_hardswish(torch::Tensor x, torch::Tensor add_input);"

# Compile the kernel at module level.
# This compiles the CUDA code into a PyTorch-compatible extension at runtime.
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish'],
    with_cuda=True,
    extra_cuda_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies HardSwish activation using a fused CUDA kernel for performance.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # nn.ConvTranspose3d with default bias=True handles the internal bias
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, 
            out_channels, 
            kernel_size, 
            stride=stride, 
            padding=padding, 
            output_padding=output_padding,
            bias=True
        )
        # Placeholder for parameter to match the original signature, though unused in forward
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = fused_ops

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added, of shape (batch_size, out_channels, D_out, H_out, W_out).
        Returns:
            torch.Tensor: Output tensor after fused addition and HardSwish.
        """
        # Step 1: Perform 3D transposed convolution
        x = self.conv_transpose(x)
        
        # Step 2: Use the fused CUDA kernel to perform x = x + add_input and then apply HardSwish logic
        # This replaces: x = x + add_input; x = x * F.hardswish(x)
        x = self.fused_op.fused_add_hardswish(x, add_input)
        
        return x

# Input parameters and metadata
batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    # Returns the inputs required for the model
    return [
        torch.rand(batch_size, in_channels, D, H, W).cuda(), 
        torch.rand(batch_size, out_channels, D * stride, H * stride, W * stride).cuda()
    ]

def get_init_inputs():
    # Returns the parameters for model initialization
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
