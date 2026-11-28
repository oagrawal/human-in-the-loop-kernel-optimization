import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code optimized for NHWC (channels_last) layout
# The convolution layer benefits from the channels_last layout on NVIDIA GPUs,
# and this custom kernel uses the contiguous channel access (NHWC) for high-performance reduction.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <algorithm>

__global__ void min_tanh_tanh_kernel_nhwc(const float* __restrict__ input, float* __restrict__ output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_spatial = N * H * W;
    if (idx >= total_spatial) return;

    // In NHWC layout, channels are contiguous for each spatial (n, h, w) pixel.
    // The starting index for the channel block of a pixel is (n * H * W + h * W + w) * C.
    // Using long long to prevent potential overflow for very large tensors.
    long long base_idx = (long long)idx * C;
    
    float min_val = std::numeric_limits<float>::max();
    
    // Contiguous access over the channel dimension ensures high bandwidth utilization
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = input[base_idx + c];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply tanh twice to the reduced value
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor min_tanh_tanh_cuda(torch::Tensor input) {
    // Expects input in channels_last (NHWC) memory format
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast), "Input must be in channels_last format");
    
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Output shape (N, 1, H, W)
    auto output = torch::empty({N, 1, H, W}, input.options());
    
    int total_spatial = N * H * W;
    int threads = 256;
    int blocks = (total_spatial + threads - 1) / threads;
    
    min_tanh_tanh_kernel_nhwc<<<blocks, threads>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W);
    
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
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Enable cudnn benchmarking for optimized algorithm selection
        torch.backends.cudnn.benchmark = True

    def forward(self, x):
        # 1. Convert to channels_last for optimal convolution performance (NHWC layout)
        # The A100 cuDNN kernel performs significantly faster in this layout.
        x = x.to(memory_format=torch.channels_last)
        x = self.conv(x)
        
        # 2. Process using the NHWC-optimized fused kernel
        # The kernel exploits the coalesced memory layout (NHWC) to reduce the channel dimension efficiently.
        x = custom_ops.min_tanh_tanh_cuda(x)
        return x

def get_inputs():
    # Return inputs on GPU
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    # Return initialization parameters
    return [16, 64, 3]
