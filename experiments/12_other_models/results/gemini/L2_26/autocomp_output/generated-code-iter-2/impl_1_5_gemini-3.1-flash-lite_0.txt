import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fusing addition, bias application, and Hardswish activation.
# The operation is: output = (conv_out + add_input + bias) * Hardswish(conv_out + add_input + bias)
# This eliminates intermediate buffer allocations and kernel launches by fusing into a single pass.
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fuse_add_bias_hardswish_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ add_input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const int num_elements,
    const int channels,
    const int spatial_size) 
{
    // idx corresponds to the linear index of the output tensor (N, C, D, H, W)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        // Calculate channel index c = (idx / spatial_size) % channels
        int c = (idx / spatial_size) % channels;
        
        // Calculate the result of (conv_out + add_input + bias)
        float val = conv_out[idx] + add_input[idx] + bias[c];
        
        // Apply Hardswish: x * ReLU6(x + 3) / 6
        // Fused as: val * (val * ReLU6(val + 3) / 6.0)
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        output[idx] = val * val * (relu6 / 6.0f);
    }
}

void fuse_add_bias_hardswish_cuda(
    torch::Tensor conv_out, 
    torch::Tensor add_input, 
    torch::Tensor bias, 
    torch::Tensor output) 
{
    const int num_elements = conv_out.numel();
    const int channels = conv_out.size(1);
    // spatial_size represents D * H * W
    const int spatial_size = num_elements / (conv_out.size(0) * channels);
    
    const int threads = 256;
    const int blocks = (num_elements + threads - 1) / threads;
    
    fuse_add_bias_hardswish_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        channels,
        spatial_size
    );
}
"""

# C++ wrapper definition for the CUDA kernel
cpp_source = """
void fuse_add_bias_hardswish_cuda(
    torch::Tensor conv_out, 
    torch::Tensor add_input, 
    torch::Tensor bias, 
    torch::Tensor output);
"""

# JIT compile the CUDA code
fuse_module = load_inline(
    name='fuse_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fuse_add_bias_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses addition, bias application, and Hardswish activation.
    Removes the internal bias addition from nn.ConvTranspose3d to avoid unoptimized aten::add_ operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        
        # ConvTranspose3d with bias enabled initially to allow PyTorch to initialize the weights.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=True 
        )
        
        # Extract the bias parameter to a custom member variable and set the layer bias to None.
        # This prevents the layer from performing an implicit (and less optimized) bias addition.
        self.bias = nn.Parameter(self.conv_transpose.bias.detach().clone())
        self.conv_transpose.bias = None

    def forward(self, x, add_input):
        """
        Forward pass with custom CUDA kernel for performance.
        """
        # Apply conv transpose
        x = self.conv_transpose(x)
        
        # Ensure inputs are contiguous for efficient memory access in CUDA
        x = x.contiguous()
        add_input = add_input.contiguous()
        bias = self.bias.contiguous()
        
        # Allocate output tensor
        output = torch.empty_like(x)
        
        # Apply fused CUDA kernel (conv_out + add_input + bias -> hardswish)
        fuse_module.fuse_add_bias_hardswish_cuda(x, add_input, bias, output)
        
        return output
