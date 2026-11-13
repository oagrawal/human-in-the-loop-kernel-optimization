import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for the fused linear + sum operation
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_linear_sum_kernel(const float* x, const float* col_sums, float bias_sum, float* out, int batch_size, int in_features) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    
    float val = bias_sum;
    const float* x_row = x + b * in_features;
    for (int i = 0; i < in_features; ++i) {
        val += x_row[i] * col_sums[i];
    }
    out[b] = val;
}

torch::Tensor custom_linear_sum(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    
    // Precompute column sums of weight and sum of bias
    // This algebraically simplifies: sum(Wx + b, dim=1) = sum(W, dim=0) * x + sum(b)
    // This reduces the complexity from O(B * F_out * F_in) to O(B * F_in)
    torch::Tensor col_sums = weight.sum(0);
    float bias_sum = bias.sum().item<float>();
    
    auto out = torch::empty({batch_size}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;
    
    fused_linear_sum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), col_sums.data_ptr<float>(), bias_sum, out.data_ptr<float>(), batch_size, in_features);
    
    return out.view({batch_size, 1});
}
"""

custom_cpp_source = "torch::Tensor custom_linear_sum(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

# Compile the inline CUDA code for the fused operation
custom_linear_sum_ops = load_inline(
    name="custom_linear_sum_ops",
    cpp_sources=custom_cpp_source,
    cuda_sources=cuda_source,
    functions=["custom_linear_sum"],
    verbose=False,
    extra_cflags=["-std=c++14", "-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        # The subsequent operations (max, mean, logsumexp) on a (batch_size, 1) tensor 
        # are mathematically identity operations. We replace the entire chain 
        # with a highly optimized fused kernel that computes sum(linear(x)) directly.
        return custom_linear_sum_ops.custom_linear_sum(x, self.linear.weight, self.linear.bias)

def get_inputs():
    return [torch.rand(1024, 8192).cuda()]

def get_init_inputs():
    return [8192, 8192]