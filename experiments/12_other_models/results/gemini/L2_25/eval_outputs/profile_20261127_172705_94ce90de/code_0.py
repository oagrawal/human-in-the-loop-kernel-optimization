import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for fusing min, tanh, and tanh
# This kernel performs a reduction over the channel dimension (dim=1)
# and applies tanh twice to the minimum value, avoiding multiple passes over memory.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <algorithm>

__global__ void min_tanh_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    if (idx >= total_elements) return;

    // Convert 1D thread index to (n, h, w)
    // NCHW layout: index = n * (C * H * W) + c * (H * W) + h * W + w
    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = std::numeric_limits<float>::max();
    int C_stride = H * W;
    int N_stride = C * H * W;
    
    // Calculate the base index for the (n, 0, h, w) coordinate
    int base_idx = n * N_stride + h * W + w;

    // Reduce over the channel dimension (dim=1)
    // Coalesced access: threads with consecutive indices access consecutive spatial locations
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = input[base_idx + c * C_stride];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply tanh twice
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor min_tanh_tanh_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Output shape is (N, 1, H, W)
    auto output = torch::empty({N, 1, H, W}, input.options());
    
    int total_elements = N * H * W;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    
    min_tanh_tanh_kernel<<<blocks, threads>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W);
    
    return output;
}
"""

cpp_source = "torch::Tensor min_tanh_tanh_cuda(torch::Tensor input);"

# Compile the custom CUDA kernel using load_inline
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['min_tanh_tanh_cuda'],
    extra_cuda_cflags=['-O3'],
    verbose=False,
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, then fuses the minimum reduction operation 
    and two Tanh activations into a single optimized CUDA kernel to minimize DRAM traffic.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # 1. Perform convolution (compute-bound)
        x = self.conv(x)
        
        # 2. Call the fused custom CUDA kernel for min(dim=1) + tanh + tanh
        # This reduces three passes over the output tensor to a single pass
        x = custom_ops.min_tanh_tanh_cuda(x)
        return x

# Input helpers
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    # Return inputs on GPU
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
