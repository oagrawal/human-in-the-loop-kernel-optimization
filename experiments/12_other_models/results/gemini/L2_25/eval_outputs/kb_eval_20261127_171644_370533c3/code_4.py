import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fusing min reduction and tanh operations.
# The kernel expects the input in 'channels_last' (NHWC) format,
# where the channel dimension C is contiguous, making memory access
# coalesced during the reduction.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void min_tanh_tanh_kernel(
    const float* __restrict__ input, 
    float* __restrict__ output, 
    int total_pixels, 
    int C) {
    
    // Each thread handles one spatial location (b, h, w)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        // Pointer to the start of the channel dimension for this spatial pixel
        const float* ptr = input + (idx * C);
        
        // Find the minimum value across the channel dimension
        float min_val = ptr[0];
        for (int c = 1; c < C; ++c) {
            float val = ptr[c];
            if (val < min_val) min_val = val;
        }

        // Apply tanh(tanh(x))
        float t = tanhf(min_val);
        output[idx] = tanhf(t);
    }
}

torch::Tensor fused_min_tanh_tanh(torch::Tensor input) {
    // Input is expected to be (N, H, W, C)
    auto sizes = input.sizes();
    int N = sizes[0];
    int H = sizes[1];
    int W = sizes[2];
    int C = sizes[3];
    int total_pixels = N * H * W;

    // Allocate output tensor for (N, H, W, 1)
    auto output = torch::empty({N, H, W, 1}, input.options());

    // Configure grid and block dimensions
    const int threads = 256;
    const int blocks = (total_pixels + threads - 1) / threads;

    min_tanh_tanh_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total_pixels,
        C
    );

    return output;
}
"""

cpp_source = "torch::Tensor fused_min_tanh_tanh(torch::Tensor input);"

# Compile the custom CUDA kernel
# We load this inline at the module level to ensure it's compiled once and cached.
fused_op = load_inline(
    name='fused_min_tanh_tanh_module',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh_tanh'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, followed by a fused minimum operation, Tanh, and Tanh.
    Optimized by fusing the reduction and activation operations into a custom CUDA kernel,
    and using channels_last memory format for efficient memory access.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused_op = fused_op

    def forward(self, x):
        # 1. Convert to channels_last to optimize memory access for the convolution
        # and the subsequent kernel.
        x = x.to(memory_format=torch.channels_last)
        
        # 2. Convolution in channels_last format
        x = self.conv(x)
        
        # 3. Apply fused kernel: min(dim=channels), then tanh, then tanh.
        # The input x is (N, H, W, C) from the conv2d layer.
        x = self.fused_op.fused_min_tanh_tanh(x)
        
        # 4. Transpose the result back to the original format (NCHW).
        # The result is currently (N, H, W, 1). To get (N, 1, H, W):
        # (N, H, W, 1) -> permute(0, 3, 1, 2) -> (N, 1, H, W)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x

# Keep helper functions for evaluation
def get_inputs():
    batch_size = 128
    in_channels = 16
    height = width = 256
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [16, 64, 3]
