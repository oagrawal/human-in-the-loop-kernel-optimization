import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Optimize cuDNN for better convolution performance
torch.backends.cudnn.benchmark = True

# CUDA source for the fused kernel
# Updated to support vectorized float4 loads for high-bandwidth channel processing
# Requires input to be in NHWC (channels_last) layout to ensure contiguous channel access
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C, int H, int W,
    long sN, long sC, long sH, long sW) {
    
    // We are processing (N, H, W) pixels in parallel.
    // Index mapping to linear global memory for output/grid launch.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    
    if (idx >= total_elements) return;

    // Decode linear index into (n, h, w) for the output
    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    // Base pointer for current pixel (n, h, w) in NHWC layout.
    // In NHWC layout, the channels are contiguous: 
    // memory_address = n*sN + h*sH + w*sW + c*sC
    // sC is 1 in channels_last.
    const float* input_pixel_ptr = input + (n * sN) + (h * sH) + (w * sW);

    float min_val = 1e30f; 

    // Vectorized loading (float4) for channel processing.
    // Assumes C is a multiple of 4, which is typical for 16/32/64/128 channel counts.
    #pragma unroll
    for (int c = 0; c < C; c += 4) {
        // Load 4 channels at once using float4
        float4 val4 = *reinterpret_cast<const float4*>(input_pixel_ptr + c * sC);
        float4 bias4 = *reinterpret_cast<const float4*>(bias + c);
        
        // Add bias
        float v0 = val4.x + bias4.x;
        float v1 = val4.y + bias4.y;
        float v2 = val4.z + bias4.z;
        float v3 = val4.w + bias4.w;
        
        // Compute min
        float min_v01 = fminf(v0, v1);
        float min_v23 = fminf(v2, v3);
        min_val = fminf(min_val, fminf(min_v01, min_v23));
    }
    
    // Apply double Tanh as requested
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias, int N, int C, int H, int W, long sN, long sC, long sH, long sW) {
    // Output tensor shape (N, H, W) effectively reduced across channels
    auto output = torch::empty({N, H, W}, input.options().memory_format(torch::contiguous_format));
    
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        sN, sC, sH, sW
    );
    
    // Reshape to (N, 1, H, W) to be compatible with standard downstream operators
    return output.view({N, 1, H, W});
}
"""

cpp_source = "torch::Tensor fused_min_tanh(torch::Tensor input, torch::Tensor bias, int N, int C, int H, int W, long sN, long sC, long sH, long sW);"

# Compile the custom kernel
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
        # Force channels_last format for cuDNN efficiency and to ensure C is contiguous
        x = x.to(memory_format=torch.channels_last)
        
        # Convolution operation
        x = self.conv(x)
        
        # Get strides for kernel
        # For channels_last: N, C, H, W shape with strides (H*W*C, 1, W*C, C)
        N, C, H, W = x.shape
        sN, sC, sH, sW = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
        
        # Custom fused kernel: Adds bias, computes Min, and Tanh+Tanh
        # This implementation requires x to be contiguous channels_last (C dim is stride 1)
        return fused_kernel_module.fused_min_tanh(x, self.bias, N, C, H, W, sN, sC, sH, sW)

def get_inputs():
    # Return batch of inputs
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    # Return initialization arguments: in_channels, out_channels, kernel_size
    return [16, 64, 3]
