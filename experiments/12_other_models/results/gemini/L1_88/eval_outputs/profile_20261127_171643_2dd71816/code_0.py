import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Define the CUDA kernel for fused GELU
# Optimization details:
# 1. Single kernel pass: Fuses pow, mul, add, tanh operations to eliminate intermediate memory I/O.
# 2. __restrict__ keyword: Informs the compiler that pointers do not alias, enabling better load/store scheduling.
# 3. Use of fast math: Enabled via -use_fast_math in compiler flags and tanhf() intrinsic for optimal hardware performance.
# 4. Element-wise fusion: Calculation is done entirely in registers.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_kernel(const float* __restrict__ input, float* __restrict__ output, size_t n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float x_sq = x * x;
        float x_cube = x_sq * x;
        
        // Constants
        // sqrt(2/pi) approx 0.7978845608
        // Using fused multiply-add operations where possible
        float inner = 0.7978845608f * (x + 0.044715f * x_cube);
        
        // Final GELU calculation
        // 0.5 * x * (1 + tanh(inner))
        output[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    size_t n = input.numel();
    
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    
    gelu_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
    
    return output;
}
"""

cpp_source = "torch::Tensor gelu_cuda(torch::Tensor input);"

# Compile and load the extension
# -O3 for optimization, -use_fast_math for faster math intrinsics (like tanhf)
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
        # for our custom kernel, which treats the tensor as a 1D array.
        return gelu_ext.gelu_cuda(x.contiguous())

# Harness variables
batch_size = 8192
dim = 8192

def get_inputs():
    # Return inputs on GPU
    return [torch.rand(batch_size, dim, device='cuda')]

def get_init_inputs():
    return []
