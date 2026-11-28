import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Updated CUDA kernel optimized for NHWC (channels_last) layout with float4 vectorization
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C, int H, int W) {
    
    // Each thread processes one (n, h, w) pixel location across all channels
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    
    if (idx >= total_elements) return;

    // For NHWC layout, channels are contiguous at the end of the memory for each (n, h, w)
    const float* input_pixel_ptr = input + (idx * C);
    
    // Using float4 for vectorized loading (C is usually a multiple of 4)
    const float4* input_ptr4 = reinterpret_cast<const float4*>(input_pixel_ptr);
    const float4* bias_ptr4 = reinterpret_cast<const float4*>(bias);
    
    float min_val = 1e30f; 

    // Process 4 channels at a time for efficiency
    #pragma unroll
    for (int c = 0; c < C / 4; ++c) {
        float4 in_val = input_ptr4[c];
        float4 b_val = bias_ptr4[c];
        
        // Add bias and find minimum
        float v0 = in_val.x + b_val.x;
        float v1 = in_val.y + b_val.y;
        float v2 = in_val.z + b_val.z;
        float v3 = in_val.w + b_val.w;
        
        min_val = fminf(min_val, v0);
        min_val = fminf(min_val, v1);
        min_val = fminf(min_val, v2);
        min_val = fminf(min_val, v3);
    }
    
    // Remainder loop if C is not a multiple of 4
    for (int c = (C / 4) * 4; c < C; ++c) {
        float val = input_pixel_ptr[c] + bias[c];
        min_val = fminf(min_val, val);
    }
    
    // Apply double Tanh
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int H = input.size(1);
    int W = input.size(2);
    int C = input.size(3);
    
    // Output is (N, H, W)
    auto output = torch::empty({N, H, W}, input.options().memory_format(torch::contiguous_format));
    
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );
    
    return output.view({N, 1, H, W});
}
"""

cpp_source = "torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias);"

# Compile the optimized kernel
fused_kernel_module = load_inline(
    name='fused_min_tanh_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh'],
    extra_cuda_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Use bias=False because we fuse the bias addition in our custom kernel
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        # Initialize bias to match default Conv2d initialization
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Convert input to channels_last to optimize both Conv2d and the fused kernel
        x = x.to(memory_format=torch.channels_last)
        # Convolution operation (now runs much faster in channels_last/NHWC)
        x = self.conv(x)
        # Custom fused kernel: Adds bias, computes Min, and Tanh+Tanh (optimized for NHWC)
        x = fused_kernel_module.fused_min_tanh(x, self.bias)
        return x

def get_inputs():
    # Return batch of inputs
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    # Return initialization arguments
    return [16, 64, 3]
