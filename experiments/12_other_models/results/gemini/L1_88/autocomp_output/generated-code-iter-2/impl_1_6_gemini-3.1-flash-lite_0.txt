import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel implementation
# 1. Increased work per thread to 8 elements (2 x float4 vector loads) to improve throughput
# 2. Used __fmaf_rn (Fused Multiply-Add) for efficient polynomial approximation
# 3. Minimized kernel overhead with a refined grid size calculation
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float gelu_op(float x) {
    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    // precomputed: sqrt_2_over_pi * coeff
    const float inner_coeff = 0.0356774614f; 
    
    float val_sq = x * x;
    float val_cu = val_sq * x;
    
    // Use fma for precision and performance
    // inner = sqrt_2_over_pi * x + inner_coeff * x^3
    float inner = __fmaf_rn(sqrt_2_over_pi, x, inner_coeff * val_cu);
    float t = tanhf(inner);
    
    return 0.5f * x * (1.0f + t);
}

__global__ void gelu_kernel_vec(const float* __restrict__ x, float* __restrict__ y, int n) {
    // Each thread processes 8 elements (2 x float4 = 8 * 4 bytes = 32 bytes)
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    
    if (idx + 7 < n) {
        // Use reinterpret_cast for float4 vector loads
        // Assuming tensor is contiguous and float32 aligned
        const float4* x_vec = reinterpret_cast<const float4*>(x + idx);
        float4* y_vec = reinterpret_cast<float4*>(y + idx);
        
        float4 val1 = x_vec[0];
        float4 val2 = x_vec[1];
        
        // Process 8 elements
        val1.x = gelu_op(val1.x);
        val1.y = gelu_op(val1.y);
        val1.z = gelu_op(val1.z);
        val1.w = gelu_op(val1.w);
        
        val2.x = gelu_op(val2.x);
        val2.y = gelu_op(val2.y);
        val2.z = gelu_op(val2.z);
        val2.w = gelu_op(val2.w);
        
        y_vec[0] = val1;
        y_vec[1] = val2;
    } else {
        // Scalar remainder handling for tensors where size is not a multiple of 8
        for (int i = idx; i < n; ++i) {
            y[i] = gelu_op(x[i]);
        }
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto n = x.numel();
    auto y = torch::empty_like(x);
    
    // Each thread processes 8 floats
    int block_size = 256;
    int grid_size = (n + (8 * block_size) - 1) / (8 * block_size);
    
    if (grid_size > 0) {
        gelu_kernel_vec<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    }
    
    return y;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the extension inline
# Using -O3 for optimization and --use_fast_math for faster approximations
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
    Optimized implementation of the GELU activation function using a custom fused,
    vectorized CUDA kernel that processes 8 elements per thread.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure input is contiguous for optimal vectorized memory access
        return gelu_ext.gelu_forward(x.contiguous())

# Required interface for evaluation
batch_size = 8192
dim = 8192

def get_inputs():
    # Returning data on GPU to match the environment
    return [torch.rand(batch_size, dim).cuda()]

def get_init_inputs():
    return []
