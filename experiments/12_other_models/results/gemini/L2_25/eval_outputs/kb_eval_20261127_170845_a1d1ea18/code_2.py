import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused min + tanh + tanh
# This kernel runs in a single pass, reducing bandwidth consumption
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void min_tanh_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int H, int W, int C) {
    // Each thread processes one pixel (n, h, w)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    // In channels_last (NHWC) layout, the C channels are contiguous for a given pixel.
    const float* in_ptr = input + (idx * C);
    
    float min_val = FLT_MAX;
    
    // Reduce over the channel dimension (dim=1 in NCHW, dim=last in NHWC)
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float val = in_ptr[c];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Apply Tanh twice fused
    float t = tanhf(min_val);
    output[idx] = tanhf(t);
}

torch::Tensor min_tanh_tanh_cuda(torch::Tensor input) {
    // Ensure the input is in channels_last format for efficient memory access
    TORCH_CHECK(input.is_contiguous(at::MemoryFormat::ChannelsLast), "Input must be channels_last memory format");
    
    auto sizes = input.sizes();
    int N = sizes[0];
    int H = sizes[1];
    int W = sizes[2];
    int C = sizes[3];
    
    // Output shape: N, H, W, 1
    // Maintain ChannelsLast format for consistency
    auto options = input.options().memory_format(at::MemoryFormat::ChannelsLast);
    auto output = torch::empty({N, H, W, 1}, options);
    
    // Calculate number of threads and blocks for the spatial grid
    int total_pixels = N * H * W;
    const int threads = 256;
    const int blocks = (total_pixels + threads - 1) / threads;
    
    min_tanh_tanh_kernel<<<blocks, threads>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, H, W, C);
    
    return output;
}
"""

cpp_source = "torch::Tensor min_tanh_tanh_cuda(torch::Tensor input);"

# Compile the extension inline
# -O3 optimization level ensures high-performance code generation
min_tanh_tanh_module = load_inline(
    name='min_tanh_tanh_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['min_tanh_tanh_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew using custom CUDA kernels and memory layout optimizations.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        # Set convolution to channels_last for A100 performance
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        # Convert input to channels_last format for the convolution
        x = x.to(memory_format=torch.channels_last)
        
        # Apply convolution (which now uses optimized channels_last kernel)
        x = self.conv(x)
        
        # Apply the fused min+tanh+tanh kernel
        # This replaces the PyTorch reduction and activation calls
        x = min_tanh_tanh_module.min_tanh_tanh_cuda(x)
        
        # Convert back to expected output format (N, 1, H, W)
        # Permute NHWC -> NCHW
        x = x.permute(0, 3, 1, 2).contiguous()
        return x
