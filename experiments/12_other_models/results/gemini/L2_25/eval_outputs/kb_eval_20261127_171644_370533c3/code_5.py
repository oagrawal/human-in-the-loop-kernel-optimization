import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel to fuse min-reduction and double tanh activation
# This kernel is designed for the channels_last (NHWC) format where the channel 
# dimension is the last dimension and thus contiguous in memory.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void min_tanh_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * H * W) {
        // Find minimum over channels (C)
        // input is NHWC (channels_last). For each (n, h, w), the channels are contiguous.
        // The offset for this (n, h, w) pixel is idx * C.
        float min_val = FLT_MAX;
        const float* ptr = input + idx * C;
        
        // Loop over channels to find the minimum value
        for (int c = 0; c < C; ++c) {
            float val = ptr[c];
            if (val < min_val) min_val = val;
        }
        
        // Apply double tanh: tanh(tanh(min_val))
        float t1 = tanhf(min_val);
        float t2 = tanhf(t1);
        output[idx] = t2;
    }
}

torch::Tensor min_tanh_tanh_cuda(torch::Tensor input) {
    // Input is expected to be in NHWC (channels_last) memory layout.
    // The logical shape is (N, C, H, W), but memory is NHWC.
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Allocate output tensor. The spatial dimension is (N, H, W), reduced to 1 channel.
    // We use (N, H, W, 1) layout initially.
    auto output = torch::empty({N, H, W, 1}, input.options());
    
    int total_elements = N * H * W;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    
    min_tanh_tanh_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, H, W, C
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor min_tanh_tanh_cuda(torch::Tensor input);"

# Compile the custom CUDA kernel using inline C++ extension
custom_op = load_inline(
    name='custom_op',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['min_tanh_tanh_cuda'],
    extra_cuda_cflags=['-O3'],
)

class ModelNew(nn.Module):
    """
    ModelNew optimized with a custom CUDA kernel and channels_last memory format.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Convert module weights to channels_last for optimized convolution performance
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        # Ensure input is channels_last for both the convolution and the custom kernel
        x = x.to(memory_format=torch.channels_last)
        x = self.conv(x)
        
        # Apply the fused kernel: min(C) -> tanh -> tanh
        x = custom_op.min_tanh_tanh_cuda(x)
        
        # The output of the kernel is (N, H, W, 1). 
        # We need (N, 1, H, W) in NCHW format to be semantically equivalent to original.
        x = x.permute(0, 3, 1, 2).contiguous()
        
        return x

def get_inputs():
    batch_size = 128
    in_channels = 16
    height = width = 256
    # Return input on GPU
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    # Return (in_channels, out_channels, kernel_size)
    return [16, 64, 3]
