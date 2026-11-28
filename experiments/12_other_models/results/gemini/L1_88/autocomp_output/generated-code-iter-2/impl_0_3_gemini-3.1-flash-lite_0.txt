import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The custom CUDA implementation uses 16-element processing per thread with 
# 4x float4 vectorization to maximize memory throughput and ILP, 
# ensuring the kernel is highly efficient on the A100 architecture.

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cmath>

// Device function to calculate the GELU activation using optimized expression
__device__ __forceinline__ float gelu_op(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    // Optimized: x + 0.044715 * x^3 -> x * (1 + 0.044715 * x^2)
    float x_sq = x * x;
    float inner = SQRT_2_OVER_PI * x * (1.0f + COEFF * x_sq);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Global kernel processing 16 elements per thread using four float4 loads
__global__ void gelu_kernel_vectorized(const float* __restrict__ x, float* __restrict__ out, int n) {
    // Each thread processes 16 elements (4 float4 vectors)
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    
    if (idx + 15 < n) {
        // Use __ldg for read-only access to help the read-only cache on A100
        float4 x_vec1 = __ldg(reinterpret_cast<const float4*>(&x[idx]));
        float4 x_vec2 = __ldg(reinterpret_cast<const float4*>(&x[idx+4]));
        float4 x_vec3 = __ldg(reinterpret_cast<const float4*>(&x[idx+8]));
        float4 x_vec4 = __ldg(reinterpret_cast<const float4*>(&x[idx+12]));
        
        float4 out_vec1, out_vec2, out_vec3, out_vec4;
        
        // Unrolling allows the compiler to schedule instructions better
        #pragma unroll
        out_vec1.x = gelu_op(x_vec1.x); out_vec1.y = gelu_op(x_vec1.y);
        out_vec1.z = gelu_op(x_vec1.z); out_vec1.w = gelu_op(x_vec1.w);
        
        #pragma unroll
        out_vec2.x = gelu_op(x_vec2.x); out_vec2.y = gelu_op(x_vec2.y);
        out_vec2.z = gelu_op(x_vec2.z); out_vec2.w = gelu_op(x_vec2.w);
        
        #pragma unroll
        out_vec3.x = gelu_op(x_vec3.x); out_vec3.y = gelu_op(x_vec3.y);
        out_vec3.z = gelu_op(x_vec3.z); out_vec3.w = gelu_op(x_vec3.w);
        
        #pragma unroll
        out_vec4.x = gelu_op(x_vec4.x); out_vec4.y = gelu_op(x_vec4.y);
        out_vec4.z = gelu_op(x_vec4.z); out_vec4.w = gelu_op(x_vec4.w);
        
        // Vectorized stores
        *reinterpret_cast<float4*>(&out[idx]) = out_vec1;
        *reinterpret_cast<float4*>(&out[idx+4]) = out_vec2;
        *reinterpret_cast<float4*>(&out[idx+8]) = out_vec3;
        *reinterpret_cast<float4*>(&out[idx+12]) = out_vec4;
    } else {
        // Handle remainders (tail elements) safely
        for (int i = idx; i < n; ++i) {
            out[i] = gelu_op(x[i]);
        }
    }
}

// C++ wrapper function to handle PyTorch tensor preparation and kernel launch
torch::Tensor gelu_forward(torch::Tensor x) {
    auto x_contig = x.contiguous();
    auto out = torch::empty_like(x_contig);
    int n = static_cast<int>(x_contig.numel());
    
    // Launch parameters: 16 elements per thread
    int threads_per_block = 256;
    // Calculate total blocks required, ensuring at least one block if n > 0
    int num_blocks = ((n + 15) / 16 + threads_per_block - 1) / threads_per_block;
    
    gelu_kernel_vectorized<<<num_blocks, threads_per_block>>>(
        x_contig.data_ptr<float>(), 
        out.data_ptr<float>(), 
        n
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the optimized inline CUDA kernel
gelu_ext = load_inline(
    name='gelu_ext_optimized',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
)

class ModelNew(nn.Module):
    """
    Optimized GELU activation module utilizing a 16-element vectorized CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # Dispatch to custom CUDA kernel
        return gelu_ext.gelu_forward(x)

def get_inputs():
    # Setup inputs for evaluation on GPU
    batch_size = 8192
    dim = 8192
    return [torch.randn(batch_size, dim).cuda()]

def get_init_inputs():
    return []
