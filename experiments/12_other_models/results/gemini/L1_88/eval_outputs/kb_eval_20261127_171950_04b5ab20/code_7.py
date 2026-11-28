import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel and the C++ wrapper
# The optimization strategy:
# 1. Vectorization: Load and store 8 floats (256 bits) per thread using float4 to maximize memory bandwidth.
# 2. Grid-Stride Loop: Allows the kernel to process arbitrary input sizes efficiently while maximizing SM occupancy.
# 3. Instruction-Level Parallelism: Increase workload per thread to hide latency and improve throughput.
# 4. Fused Math: Using fmaf (Fused Multiply-Add) to reduce precision errors and instruction count.
# 5. Occupancy: __launch_bounds__(256) ensures the compiler optimizes register usage for a specific block size.

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

// Optimized GELU calculation using fmaf for better instruction efficiency
__device__ __forceinline__ float gelu_op(float x) {
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x2 = x * x;
    float x3 = x2 * x;
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Using fmaf to compute (coeff * x^3 + x)
    float inner = sqrt_2_over_pi * fmaf(coeff, x3, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Optimized kernel using a grid-stride loop and 8-element processing per thread
// __launch_bounds__(256) optimizes register allocation for 256 threads per block
__global__ __launch_bounds__(256) void gelu_kernel_vec(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    // Process 8 elements per thread (2x float4) to increase ILP and memory throughput
    int64_t i = tid * 8;

    for (; i + 7 < n; i += stride * 8) {
        // Vectorized load (2x float4 = 8 floats = 256 bits)
        // Using reinterpret_cast for float4 vectorization
        float4 val1 = reinterpret_cast<const float4*>(x + i)[0];
        float4 val2 = reinterpret_cast<const float4*>(x + i + 4)[0];

        // Process elements
        val1.x = gelu_op(val1.x);
        val1.y = gelu_op(val1.y);
        val1.z = gelu_op(val1.z);
        val1.w = gelu_op(val1.w);

        val2.x = gelu_op(val2.x);
        val2.y = gelu_op(val2.y);
        val2.z = gelu_op(val2.z);
        val2.w = gelu_op(val2.w);

        // Vectorized store
        reinterpret_cast<float4*>(y + i)[0] = val1;
        reinterpret_cast<float4*>(y + i + 4)[0] = val2;
    }

    // Remainder handling for non-multiple-of-8 cases
    for (; i < n; ++i) {
        y[i] = gelu_op(x[i]);
    }
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto n = x.numel();
    auto y = torch::empty_like(x);
    
    int block_size = 256;
    // Dynamically calculate grid size to fit the input, capped at 1024 for saturation
    int64_t elements_per_block = (int64_t)block_size * 8;
    int grid_size = (int)std::min((int64_t)1024, (n + elements_per_block - 1) / elements_per_block);
    if (grid_size < 1) grid_size = 1;
    
    gelu_kernel_vec<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    
    return y;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the extension inline
# Using extra_cuda_cflags for optimization (-O3) and fast math to leverage hardware-accelerated math functions.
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
    Implementation of the GELU activation function using an optimized, 
    grid-stride vectorized CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure input is contiguous for optimal memory access
        return gelu_ext.gelu_forward(x.contiguous())

# Required interface for evaluation
batch_size = 8192
dim = 8192

def get_inputs():
    # Returning data on GPU to match the environment
    return [torch.rand(batch_size, dim).cuda()]

def get_init_inputs():
    return []
