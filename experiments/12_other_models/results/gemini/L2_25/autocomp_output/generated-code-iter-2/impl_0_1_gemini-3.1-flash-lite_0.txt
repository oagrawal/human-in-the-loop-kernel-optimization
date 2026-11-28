import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Custom CUDA kernel for fused Min-Reduction and Tanh
# We expect the input to be in memory_format=torch.channels_last (NHWC layout)
# This layout allows for coalesced memory access when performing channel-wise reductions.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W) {
    
    // Each thread handles one pixel location (n, h, w) across all channels
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    
    if (idx >= total_elements) return;

    // Decode linear index into (n, h, w)
    int n = idx / (H * W);
    int rem = idx % (H * W);
    int h = rem / W;
    int w = rem % W;

    // Base address for the first channel of the (n, h, w) pixel.
    // Given NHWC layout:
    // Memory address = n * (H * W * C) + h * (W * C) + w * C + c
    // We compute the base offset as (n * H * W + h * W + w) * C
    int base_idx = (n * H * W + h * W + w) * C;
    
    float min_val = 1e30f;
    
    // Coalesced access: iterate over C channels contiguously in memory
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = input[base_idx + c];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply double Tanh
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor fused_min_tanh_nhwc(torch::Tensor input) {
    // Input is expected to be in (N, C, H, W) shape but with channels_last memory format (NHWC)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Output shape (N, 1, H, W)
    auto output = torch::empty({N, 1, H, W}, input.options());
    
    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_min_tanh_nhwc_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor fused_min_tanh_nhwc(torch::Tensor input);"

# Compile the custom kernel
fused_kernel_module = load_inline(
    name='fused_min_tanh_nhwc_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh_nhwc'],
    extra_cuda_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Use nn.Conv2d with bias=True (CuDNN optimized)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)
        
        # Initialize bias to match the original requirement
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.conv.bias, -bound, bound)
        
        # Set conv to channels_last for optimized memory access in the kernel
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        # Ensure input is channels_last for efficiency (NHWC)
        x = x.to(memory_format=torch.channels_last)
        x = self.conv(x)
        # Custom fused kernel: Performs Min-Reduction and Tanh+Tanh
        # Input 'x' is already biased and in NHWC layout, providing coalesced memory access
        return fused_kernel_module.fused_min_tanh_nhwc(x)

def get_inputs():
    # Return batch of inputs
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    # Return initialization arguments: in_channels, out_channels, kernel_size
    return [16, 64, 3]
