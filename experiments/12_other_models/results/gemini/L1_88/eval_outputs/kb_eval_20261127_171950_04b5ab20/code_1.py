import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The custom CUDA implementation uses float4 vectorization and a more efficient 
# GELU approximation via expf, maximizing DRAM throughput and reducing instruction latency.

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cmath>

// GELU(x) = x / (1 + exp(-1.5957691216 * (x + 0.044715 * x^3)))
// This formula is mathematically equivalent to 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// but utilizes the faster expf function.
__device__ __forceinline__ float gelu_op(float x) {
    const float EXP_COEFF = 1.5957691216f; // 2 * sqrt(2/pi)
    const float COEFF = 0.044715f;
    float x2 = x * x;
    float x3 = x2 * x;
    float inner = EXP_COEFF * (x + COEFF * x3);
    // Sigmoid based GELU: x * sigmoid(inner) = x / (1 + exp(-inner))
    return x / (1.0f + expf(-inner));
}

// Global kernel for fused GELU, processing 4 elements per thread using float4.
// Grid-stride loop ensures optimal utilization regardless of tensor size and GPU architecture.
__global__ __launch_bounds__(256) void gelu_kernel_vectorized(const float* __restrict__ x, float* __restrict__ out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Grid-stride loop: process blocks of 4 elements to maximize DRAM throughput.
    // The loop handles tensor sizes that are not multiples of 4 or block/grid dimensions.
    for (int idx = tid * 4; idx < n; idx += stride * 4) {
        if (idx + 3 < n) {
            float4 x_vec = *reinterpret_cast<const float4*>(&x[idx]);
            float4 out_vec;
            
            out_vec.x = gelu_op(x_vec.x);
            out_vec.y = gelu_op(x_vec.y);
            out_vec.z = gelu_op(x_vec.z);
            out_vec.w = gelu_op(x_vec.w);
            
            *reinterpret_cast<float4*>(&out[idx]) = out_vec;
        } else {
            // Handle tail elements safely
            for (int i = idx; i < n; ++i) {
                out[i] = gelu_op(x[i]);
            }
        }
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    // Ensure contiguous memory for vectorized access
    auto x_contig = x.contiguous();
    auto out = torch::empty_like(x_contig);
    int n = static_cast<int>(x_contig.numel());
    
    int threads_per_block = 256;
    // Aim for sufficient blocks to saturate GPU; grid-stride handles the rest
    // 512 blocks is a safe heuristic for A100 (108 SMs) to keep all cores busy.
    int num_blocks = 512; 
    
    gelu_kernel_vectorized<<<num_blocks, threads_per_block>>>(
        x_contig.data_ptr<float>(), 
        out.data_ptr<float>(), 
        n
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the inline CUDA kernel
gelu_ext = load_inline(
    name='gelu_ext',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
)

class ModelNew(nn.Module):
    """
    Optimized GELU activation module utilizing a fused, vectorized CUDA kernel
    with an optimized sigmoid-based approximation and grid-stride processing.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        return gelu_ext.gelu_forward(x)

# Setup inputs for evaluation on GPU
batch_size = 8192
dim = 8192

def get_inputs():
    return [torch.randn(batch_size, dim).cuda()]

def get_init_inputs():
    return []
