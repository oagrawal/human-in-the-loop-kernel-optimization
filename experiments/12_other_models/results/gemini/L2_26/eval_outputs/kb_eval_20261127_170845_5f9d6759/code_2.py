import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel source code for fusing add and hardswish operations.
# We perform the operation: output = (conv_out + add_input) * hardswish(conv_out + add_input)
# which is equivalent to: (val) * (val * ReLU6(val + 3) / 6.0)
# Hardswish(x) = x * min(max(x + 3, 0), 6) / 6
# This fusion reduces global memory reads/writes by avoiding an intermediate buffer for (conv_out + add_input).
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fuse_add_hardswish_kernel(const float* __restrict__ conv_out,
                                         const float* __restrict__ add_input,
                                         float* __restrict__ output,
                                         int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = conv_out[idx] + add_input[idx];
        // Hardswish definition: val * (val * ReLU6(val + 3) / 6.0)
        // ReLU6(x) = min(max(x, 0), 6)
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        output[idx] = val * val * (relu6 / 6.0f);
    }
}

void fuse_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor output) {
    int num_elements = conv_out.numel();
    const int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    
    fuse_add_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
}
"""

# C++ wrapper definition for the CUDA kernel
cpp_source = "void fuse_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor output);"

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
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized by fusing the addition and HardSwish operations into a custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # ConvTranspose3d layer
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Note: Bias was defined in the original code, but not used in the forward pass.
        # Keeping it to maintain exact architectural compatibility.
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
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Apply fused CUDA kernel (add + hardswish)
        fuse_module.fuse_add_hardswish_cuda(x, add_input, output)
        
        return output
