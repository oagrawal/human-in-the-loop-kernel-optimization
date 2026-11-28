import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for vectorized GELU
# Optimization details:
# 1. Vectorized access: Uses float4 to perform 128-bit loads/stores, effectively saturating 
#    DRAM bandwidth which is critical for memory-bound kernels like GELU.
# 2. Instruction count: Processes 4 elements per thread to reduce addressing overhead.
# 3. Memory alignment: Relies on contiguous input to ensure 16-byte alignment, 
#    enabling coalesced, efficient memory transactions.
# 4. Math optimization: Uses -use_fast_math and hardware-accelerated tanhf().

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void __launch_bounds__(256) gelu_kernel(const float* __restrict__ input, float* __restrict__ output, size_t n) {
    // Each thread processes 4 elements (1 float4 vector)
    size_t idx = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Main loop: Process 4 elements at a time using vectorized loads
    if (idx + 3 < n) {
        // Load 4 elements in a single 128-bit transaction
        float4 in_vec = reinterpret_cast<const float4*>(input)[idx / 4];
        float4 out_vec;
        
        float vals[4] = {in_vec.x, in_vec.y, in_vec.z, in_vec.w};
        float out_vals[4];
        
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float val = vals[i];
            float x_sq = val * val;
            float x_cube = x_sq * val;
            // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            float inner = 0.7978845608f * (val + 0.044715f * x_cube);
            out_vals[i] = 0.5f * val * (1.0f + tanhf(inner));
        }
        
        out_vec.x = out_vals[0];
        out_vec.y = out_vals[1];
        out_vec.z = out_vals[2];
        out_vec.w = out_vals[3];
        
        // Store 4 elements in a single 128-bit transaction
        reinterpret_cast<float4*>(output)[idx / 4] = out_vec;
    } else {
        // Tail handling: Processes remaining elements for input sizes not divisible by 4
        for (size_t i = idx; i < n; ++i) {
            float val = input[i];
            float x_sq = val * val;
            float x_cube = x_sq * val;
            float inner = 0.7978845608f * (val + 0.044715f * x_cube);
            output[i] = 0.5f * val * (1.0f + tanhf(inner));
        }
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    size_t n = input.numel();
    
    const int threads = 256;
    const int elements_per_thread = 4;
    // Calculate required grid size for N elements (4 per thread)
    const int blocks = (n + (threads * elements_per_thread) - 1) / (threads * elements_per_thread);
    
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
gelu_ext = load_inline(
    name='gelu_ext',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['gelu_cuda'],
    with_cuda=True,
    # Use -O3 for optimization and -use_fast_math for faster math intrinsics (e.g., tanhf)
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x):
        # We ensure the input is contiguous to guarantee the 16-byte alignment 
        # required for float4 vector loads and stores.
        return gelu_ext.gelu_cuda(x.contiguous())

# Harness variables
batch_size = 8192
dim = 8192

def get_inputs():
    # Return inputs on GPU
    return [torch.rand(batch_size, dim, device='cuda')]

def get_init_inputs():
    return []
