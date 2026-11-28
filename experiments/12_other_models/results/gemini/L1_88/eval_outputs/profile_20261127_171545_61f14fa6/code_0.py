import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel with kernel fusion and float4 vectorized memory access.
# Designed for high-throughput element-wise GELU computation.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

__global__ void gelu_kernel_vec4(const float* __restrict__ x, float* __restrict__ out, int n) {
    // Each thread processes 4 elements at a time
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = vec_idx * 4;
    
    // Apply GELU formula: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Constants:
    // sqrt(2/pi) approx 0.7978845608
    const float k1 = 0.7978845608f;
    const float k2 = 0.044715f;

    auto calc = [k1, k2](float val) {
        float x3 = val * val * val;
        float inner = k1 * (val + k2 * x3);
        return 0.5f * val * (1.0f + tanhf(inner));
    };

    // Vectorized path: handle groups of 4 floats
    if (idx + 3 < n) {
        const float4* x_vec = reinterpret_cast<const float4*>(&x[idx]);
        float4* out_vec = reinterpret_cast<float4*>(&out[idx]);
        float4 in_val = *x_vec;
        
        float4 out_val;
        out_val.x = calc(in_val.x);
        out_val.y = calc(in_val.y);
        out_val.z = calc(in_val.z);
        out_val.w = calc(in_val.w);
        
        *out_vec = out_val;
    } else {
        // Scalar path: handle remaining elements if N is not divisible by 4
        for (int i = idx; i < n; ++i) {
            out[i] = calc(x[i]);
        }
    }
}

void gelu_cuda(torch::Tensor x, torch::Tensor out) {
    const int n = x.numel();
    const int n_vec = (n + 3) / 4;
    const int threads = 256;
    const int blocks = (n_vec + threads - 1) / threads;
    
    // Ensure kernel executes on the current PyTorch CUDA stream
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
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    Optimized implementation of the GELU activation function using a fused 
    CUDA kernel with vectorized memory access.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu_module
    
    def forward(self, x):
        # GELU operates element-wise; ensure contiguous layout for float4 vectorization
        if not x.is_contiguous():
            x = x.contiguous()
        
        out = torch.empty_like(x)
        self.gelu.gelu_cuda(x, out)
        return out
