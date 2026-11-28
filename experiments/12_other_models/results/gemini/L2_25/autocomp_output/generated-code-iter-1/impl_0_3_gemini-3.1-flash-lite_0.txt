import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel source code for fused min-reduction and double tanh activation
# The input is expected in channels_last (NHWC) memory format.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    // Calculate (n, h, w) index from the linear idx
    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Pointer to the start of the C-dimension for the (n, h, w) pixel.
    // In NHWC layout, the memory is laid out as N*H*W blocks of C channels.
    // stride(C) = 1, stride(W) = C, stride(H) = W*C, stride(N) = H*W*C
    const float* input_ptr = input + (n * H * W * C + h * W * C + w * C);

    // Perform the min reduction over the C dimension.
    // Since C is contiguous in memory for NHWC, this access pattern is coalesced.
    float min_val = FLT_MAX;
    for (int c = 0; c < C; ++c) {
        float val = input_ptr[c];
        if (val < min_val) min_val = val;
    }

    // Apply tanh(tanh(x))
    float res = tanhf(min_val);
    res = tanhf(res);
    
    output[idx] = res;
}

torch::Tensor fused_min_tanh(torch::Tensor input, int N, int H, int W, int C) {
    // The output tensor has shape (N, 1, H, W)
    // We create it with the same options (dtype, device) as the input.
    auto output = torch::empty({N, 1, H, W}, input.options());
    
    int total_elements = N * H * W;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    
    fused_min_tanh_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        N, H, W, C
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor fused_min_tanh(torch::Tensor input, int N, int H, int W, int C);"

# Compile the custom CUDA kernel using load_inline
fused_min_tanh_mod = load_inline(
    name='fused_min_tanh_mod',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_min_tanh'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, then a fused min-operation and Tanh chain.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        # 1. Convert input to channels_last (NHWC) format for efficient convolution and memory access.
        x = x.to(memory_format=torch.channels_last)
        
        # 2. Perform convolution
        x = self.conv(x)
        
        # 3. Call the custom fused kernel.
        # The conv output is in NHWC format (N, H, W, C).
        # We pass the dimensions explicitly to the kernel.
        # Note: PyTorch tensor shapes are (N, C, H, W), but the memory format is NHWC.
        # We map N, C, H, W to match the kernel's expectation of NHWC layout.
        # x.size(0) = N, x.size(1) = C, x.size(2) = H, x.size(3) = W
        x = fused_min_tanh_mod.fused_min_tanh(x, x.size(0), x.size(2), x.size(3), x.size(1))
        return x

# Inputs and Initialization
batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
