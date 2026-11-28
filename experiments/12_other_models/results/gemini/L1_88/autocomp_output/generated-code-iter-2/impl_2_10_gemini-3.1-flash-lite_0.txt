import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel with grid-stride loop, float4 vectorization, and optimized math intrinsics.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

// GELU constants
#define K1 0.7978845608f
#define K2 0.044715f
#define K1K2 0.0356771542f // Precomputed K1 * K2

// Optimized GELU calculation using FMA and fast math intrinsics
__device__ __forceinline__ float gelu_calc_optimized(float val) {
    // Formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Optimized: 0.5 * x * (1 + tanh(fma(K1K2, x^3, K1 * val)))
    float x2 = val * val;
    float x3 = x2 * val;
    // Using __tanhf for faster computation with --use_fast_math
    return 0.5f * val * (1.0f + __tanhf(fmaf(K1K2, x3, K1 * val)));
}

// Vectorized grid-stride kernel for maximum throughput
__global__ __launch_bounds__(256, 4) void gelu_kernel_vec4(const float* __restrict__ x, float* __restrict__ out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Grid-stride loop handles any size of N efficiently
    // We process 4 floats per thread using float4
    int i = tid * 4;
    
    while (i + 3 < n) {
        // Load aligned float4
        float4 in = *reinterpret_cast<const float4*>(&x[i]);
        
        // Calculate
        float4 res;
        res.x = gelu_calc_optimized(in.x);
        res.y = gelu_calc_optimized(in.y);
        res.z = gelu_calc_optimized(in.z);
        res.w = gelu_calc_optimized(in.w);
        
        // Store
        *reinterpret_cast<float4*>(&out[i]) = res;
        
        i += stride * 4;
    }
    
    // Cleanup tail elements for inputs not divisible by 4
    for (; i < n; ++i) {
        out[i] = gelu_calc_optimized(x[i]);
    }
}

void gelu_cuda(torch::Tensor x, torch::Tensor out) {
    const int n = x.numel();
    const int threads = 256;
    // Aim for 4 warps per SM (1024 threads) or similar occupancy
    // We use a safe number of blocks to saturate the A100
    const int blocks = std::min((n + (threads * 4) - 1) / (threads * 4), 65535);
    
    auto stream = at::cuda::getCurrentCUDAStream();
    
    gelu_kernel_vec4<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), 
        out.data_ptr<float>(), 
        n
    );
}
"""

cpp_source = "void gelu_cuda(torch::Tensor x, torch::Tensor out);"

# Compile the kernel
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
    Highly optimized GELU implementation utilizing grid-stride kernels,
    vectorized memory access, and FMA-accelerated math routines.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu_module
    
    def forward(self, x):
        # Memory alignment is critical for float4 vectorization.
        # Ensure contiguous layout to allow safe reinterpret_cast to float4.
        if not x.is_contiguous():
            x = x.contiguous()
        
        out = torch.empty_like(x)
        self.gelu.gelu_cuda(x, out)
        return out
