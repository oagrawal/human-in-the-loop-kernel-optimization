import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# High-performance CUDA implementation for GELU
# Uses vectorization and kernel splitting to maximize A100 memory bandwidth
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

// GELU math: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// Using __forceinline__ to ensure this is inlined into the kernels
__device__ __forceinline__ float gelu_calc(float val) {
    const float k1 = 0.7978845608f;
    const float k2 = 0.044715f;
    float x3 = val * val * val;
    float inner = k1 * (val + k2 * x3);
    // tanhf is hardware accelerated on A100
    return 0.5f * val * (1.0f + tanhf(inner));
}

// Main kernel: Process 4 elements per thread using float4 vectorization.
// __launch_bounds__ helps the compiler optimize register usage.
__global__ __launch_bounds__(256) 
void gelu_kernel_main(const float* __restrict__ x, float* __restrict__ out, int64_t n_vec) {
    int64_t vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vec_idx < n_vec) {
        // Cast to float4 for 128-bit memory transaction
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        float4* out_vec = reinterpret_cast<float4*>(out);
        
        float4 in_val = x_vec[vec_idx];
        float4 out_val;
        
        // Unroll calculations:
        out_val.x = gelu_calc(in_val.x);
        out_val.y = gelu_calc(in_val.y);
        out_val.z = gelu_calc(in_val.z);
        out_val.w = gelu_calc(in_val.w);
        
        out_vec[vec_idx] = out_val;
    }
}

// Remainder kernel: Process remaining elements (size < 4)
__global__ void gelu_kernel_remainder(const float* __restrict__ x, float* __restrict__ out, int64_t n, int64_t offset) {
    int64_t idx = threadIdx.x;
    if (offset + idx < n) {
        out[offset + idx] = gelu_calc(x[offset + idx]);
    }
}

void gelu_cuda(torch::Tensor x, torch::Tensor out) {
    const int64_t n = x.numel();
    const int64_t n_vec = n / 4;
    const int64_t remainder_n = n % 4;
    
    auto stream = at::cuda::getCurrentCUDAStream();
    
    // Launch main vector kernel
    if (n_vec > 0) {
        const int threads = 256;
        const int blocks = (n_vec + threads - 1) / threads;
        gelu_kernel_main<<<blocks, threads, 0, stream>>>(
            x.data_ptr<float>(), 
            out.data_ptr<float>(), 
            n_vec
        );
    }
    
    // Handle tail
    if (remainder_n > 0) {
        gelu_kernel_remainder<<<1, remainder_n, 0, stream>>>(
            x.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            n_vec * 4
        );
    }
}
"""

cpp_source = "void gelu_cuda(torch::Tensor x, torch::Tensor out);"

# Compile with fast math and O3 optimization
gelu_module = load_inline(
    name='gelu_kernel_optimized',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    """
    Optimized implementation of GELU using vectorized float4 CUDA kernels.
    The implementation is memory-bound and leverages 128-bit memory transactions.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu_module
    
    def forward(self, x):
        # Ensure contiguous layout for 128-bit alignment required for float4 loads
        if not x.is_contiguous():
            x = x.contiguous()
        
        out = torch.empty_like(x)
        self.gelu.gelu_cuda(x, out)
        return out
