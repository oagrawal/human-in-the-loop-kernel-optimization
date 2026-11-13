import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_forward_kernel(const float* x, const float* weight_col_sums, float* out, int batch_size, int input_size, float scaling_factor_div2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch_size) {
        float sum = 0.0f;
        // Algorithmic optimization:
        // Original: sum_{j,k} x[i,k] * w[j,k]
        // Optimized: sum_{k} x[i,k] * (sum_{j} w[j,k])
        // Reduces complexity from O(B*H*I) to O(B*I) + O(H*I) pre-sum
        for (int k = 0; k < input_size; ++k) {
            sum += x[i * input_size + k] * weight_col_sums[k];
        }
        out[i] = sum * scaling_factor_div2;
    }
}

torch::Tensor fused_forward_cuda(torch::Tensor x, torch::Tensor weight_col_sums, float scaling_factor) {
    int batch_size = x.size(0);
    int input_size = x.size(1);
    auto out = torch::empty({batch_size, 1}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;
    
    float scaled_val = scaling_factor / 2.0f;
    
    fused_forward_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), 
        weight_col_sums.data_ptr<float>(), 
        out.data_ptr<float>(), 
        batch_size, 
        input_size, 
        scaled_val
    );
    
    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_forward_cuda(torch::Tensor x, torch::Tensor weight_col_sums, float scaling_factor);"
)

fused_module = load_inline(
    name="fused_forward_module",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_forward_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Replace matmul+div+sum+scale with a fused CUDA kernel
        # Leverages algebraic rearrangement to reduce FLOPs significantly
        weight_col_sums = self.weight.sum(dim=0)
        return fused_module.fused_forward_cuda(x, weight_col_sums, self.scaling_factor)