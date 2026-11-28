import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused operations
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Fused kernel: bias addition + min reduction (dim 1) + 2x tanh
// The input is [N, C, H, W], bias is [C]
// The output is [N, 1, H, W]
__global__ void fused_min_tanh_tanh_kernel(
    const float* __restrict__ input, 
    const float* __restrict__ bias, 
    float* __restrict__ output, 
    int N, int C, int H, int W
) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int w = threadIdx.x;

    if (n >= N || h >= H || w >= W) return;

    float min_val = 1e30f; // Initialize with a large value
    
    // Base indices for NCHW layout
    int base_n = n * C * H * W;
    int hw_plane = H * W;
    int base_hw = h * W + w;

    // Perform reduction over channels
    for (int c = 0; c < C; ++c) {
        // Access input[n, c, h, w] and add bias[c]
        float val = input[base_n + c * hw_plane + base_hw] + bias[c];
        if (val < min_val) {
            min_val = val;
        }
    }

    // Apply tanh(tanh(x))
    float t1 = tanhf(min_val);
    float t2 = tanhf(t1);
    
    // Output is [N, 1, H, W], store result
    output[n * hw_plane + base_hw] = t2;
}

torch::Tensor fused_min_tanh_tanh_cuda(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    auto output = torch::empty({N, 1, H, W}, input.options());

    // Grid: (N, H), Block: (W)
    // N, H are <= 256 (for N=128, H=256), W=256. 
    // This fits within standard grid/block dimensions.
    dim3 grid(N, H);
    dim3 block(W);

    fused_min_tanh_tanh_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_source = "torch::Tensor fused_min_tanh_tanh_cuda(torch::Tensor input, torch::Tensor bias);"

# Compile the extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh_tanh_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3'],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Use bias=False because we handle bias addition in the custom kernel
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False)
        
        # Initialize bias parameter to match original behavior
        # We instantiate a temp layer to get the default Kaiming initialization
        with torch.no_grad():
            temp_layer = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)
            self.bias = nn.Parameter(temp_layer.bias.clone())
            
    def forward(self, x):
        # 1. Perform convolution
        x = self.conv(x)
        # 2. Fused operation: bias + min + tanh + tanh
        x = fused_ops.fused_min_tanh_tanh_cuda(x, self.bias)
        return x

# Input generator functions
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.randn(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
