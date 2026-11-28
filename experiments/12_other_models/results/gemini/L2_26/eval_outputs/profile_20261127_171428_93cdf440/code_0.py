import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA and C++ source code for the fused operation
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_kernel(const float* x, const float* add_input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // z = x + add_input
        float z = x[idx] + add_input[idx];
        
        // HardSwish(z) = z * clamp(z + 3, 0, 6) / 6
        // Fused Output = z * HardSwish(z) = z * (z * clamp(z + 3, 0, 6) / 6)
        //              = z * z * clamp(z + 3, 0, 6) / 6
        
        float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
        output[idx] = z * z * clamped / 6.0f;
    }
}

void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output) {
    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    
    fused_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
}
"""

cpp_source = "void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output);"

# Compile and load the custom kernel
fused_op = load_inline(
    name='fused_add_hardswish',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3'],
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution and a fused elementwise operation
    (addition and HardSwish activation).
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor.
            add_input (torch.Tensor): Tensor to add before activation.
        Returns:
            torch.Tensor: Output tensor after fused activation.
        """
        # Apply convolution
        x = self.conv_transpose(x)
        
        # Prepare output tensor and ensure contiguous memory for the fused kernel
        # ConvTranspose3d output might not be contiguous, ensuring it is for the kernel is necessary
        x = x.contiguous()
        add_input = add_input.contiguous()
        output = torch.empty_like(x)
        
        # Execute fused kernel to replace: x = (x + add_input) * HardSwish(x + add_input)
        fused_op.fused_add_hardswish_cuda(x, add_input, output)
        
        return output

# Setup boilerplate for evaluation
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
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(), torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
