import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# CUDA source for the fused kernel
# We optimize for memory bandwidth by using float4 vectorization and explicitly targeting NHWC format.
# Given that we convert input to channels_last, the input memory layout is [N, H, W, C].
# This allows us to perform channel-wise operations (like min reduction) efficiently.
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
    
    // Index mapping for (N, H, W)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = N * H * W;
    
    if (idx >= total_pixels) return;

    // Decode linear index into (n, h, w)
    // Input is in NHWC layout: [N, H, W, C]
    // Each pixel is a contiguous block of C floats in memory
    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    // Base pointer for the pixel (n, h, w, 0)
    // Offset = (n * H * W + h * W + w) * C
    const float* pixel_ptr = input + (n * H * W + h * W + w) * C;

    float min_val = 1e30f; 

    // Vectorized reduction over channels using float4 for maximum DRAM bandwidth efficiency.
    // C is 64 in this problem, which is a multiple of 4, ensuring alignment.
    int c = 0;
    #pragma unroll
    for (; c <= C - 4; c += 4) {
        // Load 4 channels at once
        float4 in_vec = reinterpret_cast<const float4*>(pixel_ptr + c)[0];
        float4 b_vec = reinterpret_cast<const float4*>(bias + c)[0];
        
        // Compute min across channels
        min_val = fminf(min_val, in_vec.x + b_vec.x);
        min_val = fminf(min_val, in_vec.y + b_vec.y);
        min_val = fminf(min_val, in_vec.z + b_vec.z);
        min_val = fminf(min_val, in_vec.w + b_vec.w);
    }
    
    // Handle remaining channels if any (though C=64, this loop won't run, good for robustness)
    for (; c < C; ++c) {
        float val = pixel_ptr[c] + bias[c];
        min_val = fminf(min_val, val);
    }
    
    // Apply double Tanh
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias) {
    // Input is assumed to be in channels_last (NHWC) format
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Output is (N, 1, H, W)
    auto output = torch::empty({N, 1, H, W}, input.options());
    
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    // Launch kernel
    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias);"

# Optimization settings
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

# Compile the custom kernel
fused_kernel_module = load_inline(
    name='fused_min_tanh_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh'],
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Conv2d with bias=False to fuse bias addition in our custom kernel
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        # Initialize bias to match default Conv2d initialization
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Convert input to channels_last for optimal convolution performance
        # This triggers the CuDNN path optimized for NHWC layouts
        x = x.to(memory_format=torch.channels_last)
        x = self.conv(x)
        # Apply fused CUDA kernel
        x = fused_kernel_module.fused_min_tanh(x, self.bias)
        return x

def get_inputs():
    # Return batch of inputs as per original requirements
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    # Return initialization arguments
    return [16, 64, 3]
