import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimization Plan:
# 1. Grid-Stride Loop Pattern: Replacing the fixed indexing with a grid-stride loop allows the 
#    kernel to process arbitrary tensor sizes efficiently and decouples the kernel execution logic 
#    from the grid dimensions, ensuring the GPU's streaming multiprocessors are kept busy.
# 2. Vectorized Memory Access (float4): We maintain the float4 vectorized loading/storing, 
#    which maximizes memory bandwidth saturation by reducing the number of global memory transactions.
# 3. Compiler Directives: Using __launch_bounds__ provides the compiler with information about 
#    the expected occupancy, allowing for better register allocation. #pragma unroll is used to 
#    ensure the compiler explicitly unrolls the operations, maximizing instruction-level parallelism.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>

// Device function for GELU calculation.
// __forceinline__ encourages inlining to eliminate function call overhead.
__device__ __forceinline__ float gelu_op(float x) {
    const float x_sq = x * x;
    const float x_cube = x_sq * x;
    const float inner = 0.7978845608f * (x + 0.044715f * x_cube);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Optimized GELU kernel using Grid-Stride loop and Vectorized Memory Access.
// __launch_bounds__(256) tells the compiler to optimize for 256 threads per block.
__global__ __launch_bounds__(256) void gelu_kernel_vectorized(const float* __restrict__ input, float* __restrict__ output, size_t n) {
    // Initial global index calculation
    size_t idx = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    // Total stride across the grid
    size_t stride = (size_t)blockDim.x * gridDim.x * 4;
    
    // Grid-stride loop ensures optimal throughput regardless of problem size or launch configuration
    for (; idx < n; idx += stride) {
        if (idx + 3 < n) {
            // Vectorized load: 4 floats (16 bytes) at once
            float4 in_vec = reinterpret_cast<const float4*>(input + idx)[0];
            float4 out_vec;
            
            // Explicitly unroll calculations for instruction-level parallelism
            #pragma unroll
            {
                out_vec.x = gelu_op(in_vec.x);
                out_vec.y = gelu_op(in_vec.y);
                out_vec.z = gelu_op(in_vec.z);
                out_vec.w = gelu_op(in_vec.w);
            }
            
            // Vectorized store
            reinterpret_cast<float4*>(output + idx)[0] = out_vec;
        } else {
            // Handle remainder elements if tensor size is not a multiple of 4
            for (size_t i = idx; i < n; ++i) {
                output[i] = gelu_op(input[i]);
            }
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    const size_t n = input.numel();
    auto output = torch::empty_like(input);
    
    if (n == 0) return output;
    
    // Configure launch parameters
    const int threads = 256;
    // Calculate number of vectors needed
    const int num_vectors = (int)((n + 3) / 4);
    // Determine blocks, capped to prevent excessive over-subscription
    const int blocks = std::min((num_vectors + threads - 1) / threads, 1024);
    
    gelu_kernel_vectorized<<<blocks, threads>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor gelu_cuda(torch::Tensor input);"

# Compile and load the extension
# -O3 enables compiler optimizations
# -use_fast_math enables fast math intrinsics (e.g., tanhf)
gelu_ext = load_inline(
    name='gelu_ext',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math']
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure the input is contiguous to guarantee a linear memory layout 
        # for our custom kernel and float4 memory access alignment.
        return gelu_ext.gelu_cuda(x.contiguous())

# Harness variables
batch_size = 8192
dim = 8192

def get_inputs():
    # Return inputs on GPU
    return [torch.rand(batch_size, dim, device='cuda')]

def get_init_inputs():
    return []
