import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel using a grid-stride loop, __ldg(), and efficient math.
# Designed for high-throughput element-wise GELU computation on FP32 tensors.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

// GELU calculation logic: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__device__ __forceinline__ float gelu_op(float val) {
    const float k1 = 0.7978845608f;
    const float k2 = 0.044715f;
    float x3 = val * val * val;
    return 0.5f * val * (1.0f + tanhf(k1 * (val + k2 * x3)));
}

// Grid-stride kernel to handle arbitrary input sizes efficiently
__global__ void __launch_bounds__(256) gelu_kernel_vec4(const float* __restrict__ x, float* __restrict__ out, int n) {
    const int n_vec = n / 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const float4* x_vec = reinterpret_cast<const float4*>(x);
    float4* out_vec = reinterpret_cast<float4*>(out);

    // Vectorized path using grid-stride loop
    for (int i = tid; i < n_vec; i += stride) {
        // Use __ldg to leverage read-only data cache for input loads
        // Safe because tensors are guaranteed to be contiguous and aligned in the forward pass
        float4 in_val = __ldg(&x_vec[i]);
        float4 out_val;
        
        out_val.x = gelu_op(in_val.x);
        out_val.y = gelu_op(in_val.y);
        out_val.z = gelu_op(in_val.z);
        out_val.w = gelu_op(in_val.w);
        
        out_vec[i] = out_val;
    }

    // Scalar tail handling for non-divisible by 4 lengths
    // Only executed by the first thread of the grid
    if (tid == 0) {
        for (int i = n_vec * 4; i < n; ++i) {
            out[i] = gelu_op(x[i]);
        }
    }
}

void gelu_cuda(torch::Tensor x, torch::Tensor out) {
    const int n = x.numel();
    const int threads = 256;
    const int n_vec = n / 4;
    
    // Determine grid size, capped at 1024 blocks to avoid excessive launch overhead
    // while maintaining high occupancy.
    int blocks = (n_vec + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    if (blocks == 0) blocks = 1; // Ensure at least one block for small inputs
    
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
    name='gelu_kernel',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    """
    Optimized implementation of the GELU activation function using a fused 
    CUDA kernel with vectorized memory access and grid-stride loops.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu_module
    
    def forward(self, x):
        # GELU operates element-wise; ensure contiguous layout for safe float4 vectorization
        # PyTorch tensors created via empty_like are contiguous and aligned.
        if not x.is_contiguous():
            x = x.contiguous()
        
        out = torch.empty_like(x)
        self.gelu.gelu_cuda(x, out)
        return out
