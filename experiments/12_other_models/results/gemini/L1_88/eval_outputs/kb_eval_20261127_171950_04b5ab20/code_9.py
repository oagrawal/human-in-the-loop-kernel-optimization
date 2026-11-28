import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# The CUDA source includes a vectorized kernel optimized with float4 memory access.
# The kernel processes 8 elements per thread to improve instruction-level parallelism
# and memory throughput. The wrapper handles contiguous memory checks directly,
# reducing Python-to-C++ overhead.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <math.h>

// Vectorized GELU kernel processing 8 elements (2 float4s) per thread.
__global__ void __launch_bounds__(256) gelu_kernel_vec8(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    
    // GELU formula constants
    const float k1 = 0.7978845608f;
    const float k2 = 0.044715f;

    // Lambda to compute GELU for a single float
    auto calc = [k1, k2](float val) {
        float x3 = val * val * val;
        float inner = k1 * (val + k2 * x3);
        // Using tanhf for high-performance tanh computation
        return 0.5f * val * (1.0f + tanhf(inner));
    };

    // Vectorized path for aligned memory access
    if (idx + 7 < n) {
        const float4* x_vec = reinterpret_cast<const float4*>(&x[idx]);
        float4* out_vec = reinterpret_cast<float4*>(&out[idx]);
        
        float4 in1 = x_vec[0];
        float4 in2 = x_vec[1];
        
        float4 out1, out2;
        
        out1.x = calc(in1.x); out1.y = calc(in1.y);
        out1.z = calc(in1.z); out1.w = calc(in1.w);
        out2.x = calc(in2.x); out2.y = calc(in2.y);
        out2.z = calc(in2.z); out2.w = calc(in2.w);
        
        out_vec[0] = out1;
        out_vec[1] = out2;
    } else {
        // Scalar path for remaining elements
        for (int64_t i = idx; i < n; ++i) {
            out[i] = calc(x[i]);
        }
    }
}

// C++ wrapper to handle contiguous checking and launch the kernel.
torch::Tensor gelu_forward(torch::Tensor x) {
    if (!x.is_contiguous()) {
        x = x.contiguous();
    }
    
    auto out = torch::empty_like(x);
    int64_t n = x.numel();
    if (n == 0) return out;
    
    // Each thread processes 8 elements
    int64_t n_vec = (n + 7) / 8;
    const int threads = 256;
    const int blocks = (n_vec + threads - 1) / threads;
    
    auto stream = at::cuda::getCurrentCUDAStream();
    
    gelu_kernel_vec8<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), 
        out.data_ptr<float>(), 
        n
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor gelu_forward(torch::Tensor x);"

# Compile the inline CUDA kernel
# We use --use_fast_math for the tanh approximation in the GELU calculation
gelu_module = load_inline(
    name='gelu_kernel',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_forward'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    """
    Optimized GELU implementation using a fused CUDA kernel with float4 vectorization.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu_module
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The entire forward pass, including contiguity check and allocation,
        # is handled by the compiled CUDA extension.
        return self.gelu.gelu_forward(x)
