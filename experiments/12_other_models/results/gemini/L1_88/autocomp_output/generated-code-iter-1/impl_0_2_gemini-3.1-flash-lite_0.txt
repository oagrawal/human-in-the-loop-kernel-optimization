import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Define the CUDA kernel and the C++ wrapper
# Optimized using vectorization (float4) for maximum memory bandwidth utilization.
# The kernel fuses all operations into a single DRAM-to-DRAM pass, minimizing overhead.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

// Helper to compute GELU for a single float value
__device__ __forceinline__ float gelu_op(float x) {
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float val_sq = x * x;
    float val_cu = val_sq * x;
    float inner = sqrt_2_over_pi * (x + coeff * val_cu);
    float t = tanhf(inner);
    return 0.5f * x * (1.0f + t);
}

// Fused kernel using float4 vectorization to improve memory bandwidth
__global__ void gelu_kernel_vec(const float* __restrict__ x, float* __restrict__ y, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Main loop using float4 for vectorized memory access (load/store 128-bit chunks)
    if (idx + 3 < n) {
        float4* x_vec = (float4*)(x + idx);
        float4* y_vec = (float4*)(y + idx);
        float4 val = *x_vec;
        
        val.x = gelu_op(val.x);
        val.y = gelu_op(val.y);
        val.z = gelu_op(val.z);
        val.w = gelu_op(val.w);
        
        *y_vec = val;
    } else {
        // Handle remainder for non-multiple-of-4 dimensions
        for (int i = idx; i < n; ++i) {
            y[i] = gelu_op(x[i]);
        }
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto n = x.numel();
    auto y = torch::empty_like(x);
    
    // Each thread processes 4 elements
    int block_size = 256;
    int grid_size = (n / 4 + block_size - 1) / block_size;
    
    gelu_kernel_vec<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the extension inline
# Using extra_cuda_cflags for optimization (-O3) and fast math for potentially faster tanh implementation.
gelu_ext = load_inline(
    name='gelu_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function using a custom fused, vectorized CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure input is contiguous for optimal memory access
        return gelu_ext.gelu_forward(x.contiguous())

# Required interface for evaluation
batch_size = 8192
dim = 8192

def get_inputs():
    # Returning data on GPU to match the environment
    return [torch.rand(batch_size, dim).cuda()]

def get_init_inputs():
    return []
