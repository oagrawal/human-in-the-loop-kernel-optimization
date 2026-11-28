import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The custom CUDA implementation uses float4 vectorization and grid-stride loops
# to maximize memory bandwidth utilization and GPU scheduling efficiency.

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cmath>

#define THREADS_PER_BLOCK 256

// Device function to calculate the GELU activation for a single float
__device__ __forceinline__ float gelu_op(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    float x_cubed = x * x * x;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x_cubed);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Global kernel for fused GELU using grid-stride loops and float4 vectorization.
// Using __launch_bounds__ to tell the compiler about thread usage,
// which aids in register allocation and occupancy optimization.
__global__ __launch_bounds__(THREADS_PER_BLOCK) 
void gelu_kernel_vectorized(const float* __restrict__ x, float* __restrict__ out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // We process float4 chunks, so we have n/4 vectors to process
    int num_vecs = n / 4;
    
    const float4* x_vecs = reinterpret_cast<const float4*>(x);
    float4* out_vecs = reinterpret_cast<float4*>(out);
    
    // Main vectorized loop: Processes float4 chunks per thread using grid-stride pattern
    for (int i = tid; i < num_vecs; i += stride) {
        float4 x_val = x_vecs[i];
        float4 out_val;
        
        out_val.x = gelu_op(x_val.x);
        out_val.y = gelu_op(x_val.y);
        out_val.z = gelu_op(x_val.z);
        out_val.w = gelu_op(x_val.w);
        
        out_vecs[i] = out_val;
    }
    
    // Remainder loop: Handles tail elements (if n is not a multiple of 4)
    // This allows the main loop to be perfectly vectorized without branching.
    for (int i = num_vecs * 4 + tid; i < n; i += stride) {
        out[i] = gelu_op(x[i]);
    }
}

// C++ wrapper function to handle PyTorch tensor preparation and kernel launch
torch::Tensor gelu_forward(torch::Tensor x) {
    auto x_contig = x.contiguous();
    auto out = torch::empty_like(x_contig);
    int n = static_cast<int>(x_contig.numel());
    
    // Launch parameters: 
    // We use a fixed grid size (1024 blocks * 256 threads) to effectively utilize
    // the GPU without excessive kernel launch overhead for large tensors.
    int threads_per_block = THREADS_PER_BLOCK;
    int num_blocks = 1024; 
    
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
    Optimized GELU activation module using grid-stride loops to improve 
    GPU scheduling and minimize kernel launch overhead.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        return gelu_ext.gelu_forward(x)

def get_inputs():
    batch_size = 8192
    dim = 8192
    return [torch.randn(batch_size, dim).cuda()]

def get_init_inputs():
    return []
