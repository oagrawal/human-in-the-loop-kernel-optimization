import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import math

# Define the CUDA kernel for fused GELU
# Optimization details:
# 1. Vectorized Memory Access: Uses float4 to read/write 128 bits at a time, saturating memory bandwidth more efficiently.
# 2. Loop Unrolling: Unrolls the element-wise calculations to minimize loop overhead and facilitate instruction scheduling.
# 3. Fused Multiply-Add (FMA): Uses fmaf intrinsics to reduce instruction count and improve numerical precision.
# 4. Correct Grid Dimensions: Ensures all elements are covered by calculating blocks correctly for the 4-elements-per-thread load.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_kernel(const float* __restrict__ input, float* __restrict__ output, size_t n) {
    size_t idx = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Process in chunks of 4 using float4 for vectorized memory access
    if (idx + 3 < n) {
        float4 in = reinterpret_cast<const float4*>(input)[idx / 4];
        float4 out;
        
        float x_vals[4] = {in.x, in.y, in.z, in.w};
        float out_vals[4];
        
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float xi = x_vals[i];
            float x_cube = xi * xi * xi;
            // inner = 0.7978845608 * (xi + 0.044715 * xi^3)
            // Using fmaf for (0.044715 * xi^3 + xi)
            float inner = fmaf(0.044715f, x_cube, xi) * 0.7978845608f;
            // out = 0.5 * xi * (1 + tanh(inner))
            // = 0.5 * xi + 0.5 * xi * tanh(inner)
            // Using fmaf for (0.5 * xi * tanh(inner) + 0.5 * xi)
            out_vals[i] = fmaf(0.5f * xi, tanhf(inner), 0.5f * xi);
        }
        
        out.x = out_vals[0];
        out.y = out_vals[1];
        out.z = out_vals[2];
        out.w = out_vals[3];
        
        reinterpret_cast<float4*>(output)[idx / 4] = out;
    } else {
        // Handle remaining elements (if n is not a multiple of 4)
        for (size_t i = idx; i < n; ++i) {
            float xi = input[i];
            float x_cube = xi * xi * xi;
            float inner = fmaf(0.044715f, x_cube, xi) * 0.7978845608f;
            output[i] = fmaf(0.5f * xi, tanhf(inner), 0.5f * xi);
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    size_t n = input.numel();
    
    const int threads = 256;
    // Each thread processes 4 elements, so a block processes 256 * 4 = 1024 elements.
    const int elements_per_block = threads * 4;
    const int blocks = (n + elements_per_block - 1) / elements_per_block;
    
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
