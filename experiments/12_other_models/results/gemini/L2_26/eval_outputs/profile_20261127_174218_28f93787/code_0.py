import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA source code with the fused kernel
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

// Fused kernel for element-wise addition and HardSwish activation
// Logic: x = x + add_input
//        output = x * HardSwish(x)
//        HardSwish(x) = x * ReLU6(x + 3) / 6
// Note: We use __restrict__ to inform the compiler that pointers do not alias, 
// allowing for better load/store optimizations.
__global__ void fused_add_hardswish_kernel(
    const float* __restrict__ conv_out, 
    const float* __restrict__ add_input, 
    float* __restrict__ output, 
    size_t n
) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = conv_out[idx] + add_input[idx];
        
        // Calculate HardSwish: val * ReLU6(val + 3) / 6
        // ReLU6(x) = min(max(x, 0.0f), 6.0f)
        float hswish_scale = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
        
        // Final result: val * (val * hswish_scale)
        output[idx] = val * val * hswish_scale;
    }
}

torch::Tensor fused_add_hardswish(torch::Tensor conv_out, torch::Tensor add_input) {
    // Ensure inputs are contiguous
    TORCH_CHECK(conv_out.is_contiguous(), "conv_out must be contiguous");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous");
    
    auto output = torch::empty_like(conv_out);
    size_t n = conv_out.numel();
    
    // Calculate grid and block dimensions
    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    
    // Launch kernel
    fused_add_hardswish_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        n
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor fused_add_hardswish(torch::Tensor conv_out, torch::Tensor add_input);"

# Compile the extension
# Using -O3 and -use_fast_math for maximum performance on A100
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew performs a 3D transposed convolution, adds an input tensor, 
    and applies HardSwish activation using a fused CUDA kernel for optimization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        # Bias parameter kept to maintain compatibility with original architecture, though unused in forward
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        """
        # Execute Transposed Convolution
        x = self.conv_transpose(x)
        
        # Ensure inputs are contiguous for efficient memory access in CUDA
        x = x.contiguous()
        add_input = add_input.contiguous()
        
        # Fused kernel for addition + HardSwish
        return fused_ops.fused_add_hardswish(x, add_input)


# Helper functions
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
    return [
        torch.rand(batch_size, in_channels, D, H, W).cuda(), 
        torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()
    ]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
