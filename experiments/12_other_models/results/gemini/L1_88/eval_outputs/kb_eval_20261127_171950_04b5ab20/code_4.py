import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Define the CUDA kernel and the C++ wrapper
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

#define SQRT_2_OVER_PI 0.7978845608f
#define GELU_COEFF 0.044715f

// Optimized GELU calculation using FMA for better instruction throughput
__device__ __forceinline__ float gelu_op(float x) {
    float val_sq = x * x;
    // Fused Multiply-Add: (coeff * val_sq) * x + x
    // Equivalent to x + coeff * x^3, but uses FMA for precision and speed
    float inner = SQRT_2_OVER_PI * __fmaf_rn(GELU_COEFF * val_sq, x, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Optimized fused kernel with increased thread-level granularity
// We process 16 elements per thread (4 float4 chunks) to reduce loop overhead and latency
__global__ void __launch_bounds__(256) gelu_kernel_optimized(const float* __restrict__ x, float* __restrict__ y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid * 16; // 16 elements per thread
    
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    float4* y_vec = reinterpret_cast<float4*>(y);
    
    // Process 4 chunks of 4 elements (16 total per thread)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int current_vec_idx = (idx / 4) + i;
        int current_idx = idx + (i * 4);
        
        if (current_idx + 3 < n) {
            // Explicitly use __ldg for read-only memory cache (L1/Read-Only Cache)
            float4 val = __ldg(x_vec + current_vec_idx);
            
            val.x = gelu_op(val.x);
            val.y = gelu_op(val.y);
            val.z = gelu_op(val.z);
            val.w = gelu_op(val.w);
            
            y_vec[current_vec_idx] = val;
        } else if (current_idx < n) {
            // Remainder handling
            for (int j = 0; j < 4; ++j) {
                if (current_idx + j < n) {
                    y[current_idx + j] = gelu_op(x[current_idx + j]);
                }
            }
        }
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto n = x.numel();
    auto y = torch::empty_like(x);
    
    int block_size = 256;
    // Each thread processes 16 elements (4 * float4)
    int elements_per_thread = 16;
    int elements_per_block = block_size * elements_per_thread;
    int grid_size = (n + elements_per_block - 1) / elements_per_block;
    
    gelu_kernel_optimized<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the extension inline
# Using --use_fast_math for faster tanh implementations and -O3 for max optimization
gelu_ext = load_inline(
    name='gelu_extension_optimized',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function using a highly optimized,
    loop-unrolled vectorized CUDA kernel.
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
    return [torch.rand(batch_size, dim).cuda()]

def get_init_inputs():
    return []
