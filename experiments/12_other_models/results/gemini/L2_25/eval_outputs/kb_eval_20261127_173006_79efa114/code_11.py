import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# CUDA source code: optimized for NHWC memory layout and shared memory usage
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <limits>

__global__ void min_tanh_tanh_fused_nhwc_kernel(
    const float* __restrict__ input, 
    const float* __restrict__ bias, 
    float* __restrict__ output, 
    int N, int C, int H, int W
) {
    // Dynamic shared memory for bias
    extern __shared__ float s_bias[];
    int tid = threadIdx.x;

    // Load bias into shared memory for fast, coalesced access
    // This assumes C is small enough to fit (which is standard for conv layers)
    for (int i = tid; i < C; i += blockDim.x) {
        s_bias[i] = bias[i];
    }
    __syncthreads();

    // The kernel is launched with grid dim over spatial pixels (N*H*W)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_spatial = N * H * W;
    if (idx >= total_spatial) return;

    // In NHWC layout, the memory index for the spatial pixel is idx * C
    int base_idx = idx * C;

    float min_val = std::numeric_limits<float>::max();

    // Perform bias addition and min reduction
    // Because input is NHWC, we access contiguous memory for consecutive c
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = input[base_idx + c] + s_bias[c];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply tanh twice
    output[idx] = tanhf(tanhf(min_val));
}

torch::Tensor min_tanh_tanh_fused_cuda(torch::Tensor input, torch::Tensor bias) {
    // Check if input is channels_last
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast), "Input must be channels_last");
    
    int N = input.size(0);
    int H = input.size(1);
    int W = input.size(2);
    int C = input.size(3);
    
    // Create output with the same memory format as input, but with 1 channel
    // We treat the output spatially as (N, H, W)
    auto output = torch::empty({N, H, W}, input.options().memory_format(at::MemoryFormat::Contiguous));
    
    int total_spatial = N * H * W;
    int threads = 256;
    int blocks = (total_spatial + threads - 1) / threads;
    
    // Shared memory size is C * sizeof(float)
    size_t shared_mem_size = C * sizeof(float);
    
    min_tanh_tanh_fused_nhwc_kernel<<<blocks, threads, shared_mem_size>>>(
        input.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        output.data_ptr<float>(), 
        N, C, H, W
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor min_tanh_tanh_fused_cuda(torch::Tensor input, torch::Tensor bias);"

# Compile the custom CUDA kernel using load_inline
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['min_tanh_tanh_fused_cuda'],
    extra_cuda_cflags=['-O3'],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Use bias=False and enforce channels_last memory format for the convolution
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False).to(memory_format=torch.channels_last)
        
        # Standard Conv2d bias initialization
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # Ensure input is in channels_last format for coalesced memory access
        x = x.to(memory_format=torch.channels_last)
        
        # 1. Perform convolution (without bias)
        # cuDNN is optimized for channels_last convolution
        x = self.conv(x)
        
        # 2. Call the fused custom CUDA kernel for bias add + min(dim=1) + tanh + tanh
        # Kernel handles the reduction over the last dimension (C)
        x = custom_ops.min_tanh_tanh_fused_cuda(x, self.bias)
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
