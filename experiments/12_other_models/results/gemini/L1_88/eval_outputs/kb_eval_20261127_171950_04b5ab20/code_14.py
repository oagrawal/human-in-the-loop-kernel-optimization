import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimization details:
# 1. Vectorized Memory Access: By treating the input and output as `float4` types, we load/store 
#    4 floats (16 bytes) at a time. This utilizes wider memory bandwidth, which is critical
#    for a memory-bound kernel on the A100.
# 2. Maintained Semantic Equivalence: Added a tail-handling mechanism to ensure correctness 
#    if the tensor size is not a multiple of 4.
# 3. Compiler Optimizations: -arch=sm_80 targets A100 specifically, -use_fast_math enables optimized intrinsics.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <math.h>

// GELU activation function implementation
// Using __forceinline__ to ensure this is expanded into the kernel, preventing function call overhead.
__device__ __forceinline__ float gelu_op(float x) {
    const float k1 = 0.7978845608f;
    const float k2 = 0.044715f;
    float x_sq = x * x;
    float x_cube = x_sq * x;
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // tanhf is a fast math intrinsic when compiled with -use_fast_math
    return 0.5f * x * (1.0f + tanhf(k1 * (x + k2 * x_cube)));
}

__global__ void gelu_kernel(const float* __restrict__ input, float* __restrict__ output, size_t n) {
    // Vectorized pointer access for 128-bit loads/stores (float4 = 4 floats)
    const float4* in_ptr = reinterpret_cast<const float4*>(input);
    float4* out_ptr = reinterpret_cast<float4*>(output);
    
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t num_vec = n / 4;
    
    // Vectorized path: Process 4 elements at once
    if (tid < num_vec) {
        float4 in_val = in_ptr[tid];
        float4 out_val;
        
        out_val.x = gelu_op(in_val.x);
        out_val.y = gelu_op(in_val.y);
        out_val.z = gelu_op(in_val.z);
        out_val.w = gelu_op(in_val.w);
        
        out_ptr[tid] = out_val;
    }
    
    // Remainder handling (if n is not a multiple of 4)
    // Only thread 0 of the grid handles the remainder to avoid branching overhead for others
    if (tid == 0) {
        for (size_t i = num_vec * 4; i < n; ++i) {
            output[i] = gelu_op(input[i]);
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    size_t n = input.numel();
    
    const int threads = 256;
    size_t num_vec = n / 4;
    const int blocks = (num_vec + threads - 1) / threads;
    
    // Ensure we launch at least one block to handle the remainder loop
    int launch_blocks = (blocks > 0) ? blocks : 1;
    
    gelu_kernel<<<launch_blocks, threads>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor gelu_cuda(torch::Tensor input);"

# Compile and load extension
# We use -arch=sm_80 for NVIDIA A100 optimization and -use_fast_math for fast tanh approximation.
gelu_ext = load_inline(
    name='gelu_ext_optimized',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80']
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # GELU input usually is contiguous, but we ensure it to guarantee 
        # that the memory layout is compatible with float4 vectorization.
        return gelu_ext.gelu_cuda(x.contiguous())
