import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
__global__ void min_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, 
                                int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hw = height * width;
    int total_elements = batch_size * hw;
    
    if (idx < total_elements) {
        int b = idx / hw;
        int offset = b * channels * hw;
        
        float min_val = input[offset];
        int stride_c = hw;
        for (int c = 1; c < channels; ++c) {
            float val = input[offset + c * stride_c];
            if (val < min_val) min_val = val;
        }
        
        // Apply tanh twice in-register to avoid global memory writes for intermediate activations
        min_val = tanhf(min_val);
        min_val = tanhf(min_val);
        
        output[idx] = min_val;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda_runtime.h>

__global__ void min_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, 
                                int batch_size, int channels, int height, int width);

torch::Tensor min_tanh_forward(torch::Tensor input) {
    AT_ASSERTM(input.is_cuda(), "Input tensor must be on CUDA");
    AT_ASSERTM(input.dim() == 4, "Input must be 4D tensor [B, C, H, W]");
    
    auto batch_size = input.size(0);
    auto channels   = input.size(1);
    auto height     = input.size(2);
    auto width      = input.size(3);
    
    // Output shape: [B, 1, H, W] to match torch.min(..., keepdim=True)[0]
    auto output = torch::empty({batch_size, 1, height, width}, input.options());
    
    int threads = 256;
    int blocks  = (batch_size * height * width + threads - 1) / threads;
    
    min_tanh_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        batch_size, channels, height, width
    );
    
    return output;
}
"""

# Compile and load the custom operations
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['min_tanh_forward'],
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses channel-wise minimum and double Tanh 
    into a single inline CUDA kernel to reduce memory traffic and kernel launch overhead.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh + tanh with fused CUDA kernel
        x = custom_ops.min_tanh_forward(x)
        return x

# Helper functions for evaluation (as requested in original)
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width, device='cuda')]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
