import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The custom CUDA implementation utilizes vectorized float4 loads/stores to saturate
# the A100 memory bandwidth. We optimize this with FMA instructions for GELU
# computation, __launch_bounds__ for register optimization, and explicit CUDA
# stream management to ensure efficient, asynchronous execution.

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <cmath>
#include <c10/cuda/CUDAStream.h>

// Device function to calculate the GELU activation for a single float
__device__ __forceinline__ float gelu_op(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    float x_cubed = x * x * x;
    // Use fmaf for faster, more accurate calculation: COEFF * x_cubed + x
    float inner = SQRT_2_OVER_PI * fmaf(COEFF, x_cubed, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Global kernel for fused GELU, processing 4 elements per thread using float4
// __launch_bounds__ helps the compiler optimize register usage for the specified block size
__global__ void __launch_bounds__(256) gelu_kernel_vectorized(const float* __restrict__ x, float* __restrict__ out, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Process 4 elements per thread using float4 vector loads/stores
    if (idx + 3 < n) {
        float4 x_vec = *reinterpret_cast<const float4*>(&x[idx]);
        float4 out_vec;
        
        out_vec.x = gelu_op(x_vec.x);
        out_vec.y = gelu_op(x_vec.y);
        out_vec.z = gelu_op(x_vec.z);
        out_vec.w = gelu_op(x_vec.w);
        
        *reinterpret_cast<float4*>(&out[idx]) = out_vec;
    } else {
        // Handle remainders (tail elements) safely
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
    
    // Launch parameters
    int threads_per_block = 256;
    // Each thread processes 4 floats (1 float4)
    int elements_per_block = threads_per_block * 4;
    // Robust calculation to ensure coverage for all tensor sizes
    int num_blocks = (n + elements_per_block - 1) / elements_per_block;
    
    // Launch kernel on the current PyTorch stream to maintain ordering
    gelu_kernel_vectorized<<<num_blocks, threads_per_block, 0, at::cuda::getCurrentCUDAStream()>>>(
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
    to minimize memory latency and maximize DRAM throughput on A100.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # Dispatch to custom CUDA kernel
        return gelu_ext.gelu_forward(x)

# Setup inputs for evaluation on GPU
batch_size = 8192
dim = 8192

def get_inputs():
    # Return tensor on the device
    return [torch.randn(batch_size, dim).cuda()]

def get_init_inputs():
    return []
