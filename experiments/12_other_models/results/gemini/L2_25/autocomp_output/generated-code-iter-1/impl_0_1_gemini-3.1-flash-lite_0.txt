import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Custom CUDA Kernel source
# We fuse:
# 1. Bias Addition (since we set bias=False in Conv2d)
# 2. Reduction (torch.min over dim=1)
# 3. Activation (double tanh)
# This reduces global memory traffic significantly.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

// Fused kernel: Bias Addition + Reduction (Min) + Double Tanh
// Optimized for NCHW format
__global__ void fused_min_tanh_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ bias, 
    float* __restrict__ y, 
    const int N, 
    const int C, 
    const int H, 
    const int W
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pixels = N * H * W;

    if (idx >= total_pixels) return;

    // Decode (n, h, w) from linear index
    // NCHW layout: x[n, c, h, w] -> index = n*C*H*W + c*H*W + h*W + w
    const int n = idx / (H * W);
    const int rem = idx % (H * W);
    const int h = rem / W;
    const int w = rem % W;

    float min_val = FLT_MAX;

    // Strides for NCHW
    const int channel_stride = H * W;
    const int n_stride = C * channel_stride;
    const int base_idx = n * n_stride + h * W + w;

    // Perform reduction over channels
    // Since C is typically a power of 2 (or small), this fits well in L1 cache
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = x[base_idx + c * channel_stride] + bias[c];
        if (val < min_val) {
            min_val = val;
        }
    }

    // Apply double tanh activation
    min_val = tanhf(min_val);
    min_val = tanhf(min_val);

    y[idx] = min_val;
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    // Ensure inputs are contiguous
    x = x.contiguous();
    bias = bias.contiguous();

    const int N = x.size(0);
    const int C = x.size(1);
    const int H = x.size(2);
    const int W = x.size(3);
    
    // Output is (N, 1, H, W)
    auto y = torch::empty({N, 1, H, W}, x.options());
    
    const int total_threads = N * H * W;
    const int threads_per_block = 256;
    const int num_blocks = (total_threads + threads_per_block - 1) / threads_per_block;

    fused_min_tanh_kernel<<<num_blocks, threads_per_block>>>(
        x.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        y.data_ptr<float>(), 
        N, C, H, W
    );
    
    return y;
}
"""

cpp_source = "torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias);"

# Compile the inline CUDA code
fused_module = load_inline(
    name='fused_min_tanh_module',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution and applies a fused min-tanh operation using a custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Convolution without bias to be handled in the fused kernel
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        # Initialization
        nn.init.kaiming_uniform_(self.conv.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.conv.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Convolution output: [N, C, H, W]
        x = self.conv(x)
        # Fused kernel takes care of bias add, min(dim=1), and double tanh
        return fused_module.fused_min_tanh_cuda(x, self.bias)

# Input setup functions
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
