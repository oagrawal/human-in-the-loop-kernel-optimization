import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source with the fused bias+add+hardswish kernel
# This kernel operates on 5D tensors in channels_last_3d (NDHWC) layout.
# By fusing operations, we reduce memory bandwidth usage and kernel launch overhead.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_add_bias_add_hardswish_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ add_input, 
    const float* __restrict__ bias, 
    float* __restrict__ output, 
    int n, 
    int C) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // In channels_last_3d (NDHWC), the channel is the last dimension (fastest-varying).
        // Therefore, idx % C gives the channel index efficiently.
        int channel = idx % C;
        
        // Fused calculation: z = x + add_input + bias
        // Since we are in channels_last_3d, x and add_input are aligned by channel index.
        float z = x[idx] + add_input[idx] + bias[channel];
        
        // HardSwish(z) = z * clamp(z + 3, 0, 6) / 6
        // Fused Output = z * HardSwish(z) = z * (z * clamp(z + 3, 0, 6) / 6)
        //              = z * z * clamp(z + 3, 0, 6) / 6
        
        float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
        output[idx] = z * z * clamped / 6.0f;
    }
}

void fused_add_bias_add_hardswish_cuda(
    torch::Tensor x, 
    torch::Tensor add_input, 
    torch::Tensor bias, 
    torch::Tensor output, 
    int C) {
    
    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    
    fused_add_bias_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n, 
        C
    );
}
"""

cpp_source = """
void fused_add_bias_add_hardswish_cuda(
    torch::Tensor x, 
    torch::Tensor add_input, 
    torch::Tensor bias, 
    torch::Tensor output, 
    int C);
"""

# Compile and load the custom kernel with O3 optimization
fused_op = load_inline(
    name='fused_add_bias_add_hardswish',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_bias_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3'],
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew:
    - Uses channels_last_3d memory format throughout to avoid layout conversions.
    - Fuses bias addition into the custom CUDA kernel, avoiding extra kernel launches.
    - Fuses elementwise addition and activation into a single memory pass.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Use bias=False because we fuse the bias addition into our custom kernel
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=False 
        )
        # Register bias as a learnable parameter
        self.bias = nn.Parameter(torch.randn(out_channels))
        self.out_channels = out_channels

    def forward(self, x, add_input):
        # Ensure inputs are in channels_last_3d layout.
        # ConvTranspose3d will respect this layout, keeping output in channels_last_3d.
        x = x.to(memory_format=torch.channels_last_3d)
        add_input = add_input.to(memory_format=torch.channels_last_3d)
        
        # Apply convolution
        x = self.conv_transpose(x)
        
        # Prepare output tensor
        output = torch.empty_like(x)
        
        # Execute fused kernel to replace: 
        # x = (conv(x) + bias + add_input) * HardSwish(conv(x) + bias + add_input)
        fused_op.fused_add_bias_add_hardswish_cuda(
            x, add_input, self.bias, output, self.out_channels
        )
        
        return output
