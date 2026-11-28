import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The custom CUDA implementation uses float4 vectorization to maximize 
# memory bandwidth utilization on the A100 GPU.
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cmath>

// Device function to calculate the GELU activation for a single float.
// Marked as __forceinline__ to ensure it is inlined into the kernel,
// avoiding function call overhead.
__device__ __forceinline__ float gelu_op(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    float x_cubed = x * x * x;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x_cubed);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Global kernel for fused GELU, processing 4 elements per thread using float4.
// Added __launch_bounds__ to help the compiler optimize register usage.
__global__ __launch_bounds__(256) void gelu_kernel_vectorized(const float* __restrict__ x, float* __restrict__ out, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Process 4 elements per thread using float4 vector loads/stores
    // This assumes input/output tensors are 16-byte aligned, which is standard for PyTorch contiguous tensors
    if (idx + 3 < n) {
        float4 x_vec = *reinterpret_cast<const float4*>(&x[idx]);
        float4 out_vec;
        
        // Direct access is efficient and allows for optimal instruction pipelining
        out_vec.x = gelu_op(x_vec.x);
        out_vec.y = gelu_op(x_vec.y);
        out_vec.z = gelu_op(x_vec.z);
        out_vec.w = gelu_op(x_vec.w);
        
        *reinterpret_cast<float4*>(&out[idx]) = out_vec;
    } else {
        // Handle remainders (tail elements) safely
        #pragma unroll
        for (int i = idx; i < n; ++i) {
            out[i] = gelu_op(x[i]);
        }
    }
}

// C++ wrapper function to handle PyTorch tensor preparation and kernel launch
torch::Tensor gelu_forward(torch::Tensor x) {
    // Ensure contiguous memory for vectorized indexing
    auto x_contig = x.contiguous();
    auto out = torch::empty_like(x_contig);
    int n = static_cast<int>(x_contig.numel());
    
    // Launch parameters: 4 elements per thread
    int threads_per_block = 256;
    int num_blocks = (n / 4 + threads_per_block - 1) / threads_per_block;
    
    gelu_kernel_vectorized<<<num_blocks, threads_per_block>>>(
        x_contig.data_ptr<float>(), 
        out.data_ptr<float>(), 
        n
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the inline CUDA kernel with architecture-specific flags
# -arch=sm_80 is used to target the A100 GPU architecture for maximum performance.
gelu_ext = load_inline(
    name='gelu_ext',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math', '-arch=sm_80'],
)

class ModelNew(nn.Module):
    """
    Optimized GELU activation module utilizing a fused, vectorized CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        return gelu_ext.gelu_forward(x)

# Setup inputs for evaluation on GPU
batch_size = 8192
dim = 8192

def get_inputs():
    # Return tensor on the device
    return [torch.randn(batch_size, dim).cuda()]

def get_init_inputs():
    return []
