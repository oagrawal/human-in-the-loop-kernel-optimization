import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel and the C++ wrapper.
# Optimization Strategy:
# 1. Increased Work-per-thread: Refactored to process 16 elements per thread (4 * float4).
#    This significantly improves instruction-to-memory overhead ratio, better saturating the 
#    A100's high memory bandwidth.
# 2. Vectorized Memory Access: Explicitly used float4 (128-bit) loads and stores to ensure 
#    coalesced memory access.
# 3. Kernel Compilation Flags: Added -arch=sm_80 to explicitly enable A100-specific compiler optimizations
#    and --use_fast_math for efficient tanh implementation.
# 4. Occupancy Hint: Used __launch_bounds__ to assist the compiler in register allocation.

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

// Optimized fused kernel using 16 elements per thread (4 x float4)
// __launch_bounds__(256) informs the compiler of our thread block size, improving register allocation.
__global__ __launch_bounds__(256) void gelu_kernel_vec(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid * 16;
    
    // Process 16 elements (4 x float4) per thread to maximize memory bandwidth usage
    // Check if we can safely perform 4 vectorized loads (64 bytes total)
    if (idx + 15 < n) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int offset = idx + k * 4;
            // Load 128-bit chunk
            float4 val = reinterpret_cast<const float4*>(x + offset)[0];
            
            // Perform computation
            val.x = gelu_op(val.x);
            val.y = gelu_op(val.y);
            val.z = gelu_op(val.z);
            val.w = gelu_op(val.w);
            
            // Store 128-bit chunk
            reinterpret_cast<float4*>(y + offset)[0] = val;
        }
    } else {
        // Handle remainder for non-multiple-of-16 dimensions
        for (int i = idx; i < n; ++i) {
            y[i] = gelu_op(x[i]);
        }
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto n = x.numel();
    auto y = torch::empty_like(x);
    
    int block_size = 256;
    // Calculate grid size: 16 elements per thread
    int num_threads = (n + 15) / 16;
    int grid_size = (num_threads + block_size - 1) / block_size;
    
    gelu_kernel_vec<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the extension inline
# Using -arch=sm_80 for A100 architectural optimization.
gelu_ext = load_inline(
    name='gelu_extension_optimized',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math', '-arch=sm_80']
)

class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function using an optimized 
    fused, vectorized CUDA kernel (16 elements/thread).
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure input is contiguous for optimal aligned memory access
        return gelu_ext.gelu_forward(x.contiguous())

# Required interface for evaluation
batch_size = 8192
dim = 8192

def get_inputs():
    # Returning data on GPU to match the environment
    return [torch.rand(batch_size, dim).cuda()]

def get_init_inputs():
    return []
