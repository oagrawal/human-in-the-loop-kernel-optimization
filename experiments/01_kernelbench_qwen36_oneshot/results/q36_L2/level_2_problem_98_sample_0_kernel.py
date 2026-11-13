import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_post_matmul_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_post_matmul_kernel(const float* input, float* output, int batch_size, int out_features, int pool_kernel_size, float scale_factor) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;

    float max_val = -1e30f;
    int num_chunks = out_features / pool_kernel_size;
    const float* row_ptr = input + b * out_features;
    
    const float sqrt_2_over_pi = 0.7978845608028654f;
    const float gelu_coeff = 0.044715f;

    for (int c = 0; c < num_chunks; ++c) {
        float sum = 0.0f;
        const float* chunk_ptr = row_ptr + c * pool_kernel_size;
        for (int i = 0; i < pool_kernel_size; ++i) {
            sum += chunk_ptr[i];
        }
        float avg = sum * (1.0f / (float)pool_kernel_size);
        
        float x = avg;
        float x3 = x * x * x;
        float gelu_val = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + gelu_coeff * x3)));
        
        float scaled = gelu_val * scale_factor;
        if (scaled > max_val) {
            max_val = scaled;
        }
    }
    output[b] = max_val;
}

torch::Tensor fused_post_matmul_cuda(torch::Tensor input, int pool_kernel_size, float scale_factor) {
    auto batch_size = input.size(0);
    auto out_features = input.size(1);
    auto output = torch::empty({batch_size}, input.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;
    
    fused_post_matmul_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        batch_size, 
        out_features, 
        pool_kernel_size, 
        scale_factor
    );
    
    return output;
}
"""

fused_post_matmul_cpp = "torch::Tensor fused_post_matmul_cuda(torch::Tensor input, int pool_kernel_size, float scale_factor);"

fused_post_matmul = load_inline(
    name="fused_post_matmul",
    cpp_sources=fused_post_matmul_cpp,
    cuda_sources=fused_post_matmul_source,
    functions=["fused_post_matmul_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.pool_kernel_size = pool_kernel_size
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.linear(x)
        x = fused_post_matmul.fused_post_matmul_cuda(x, self.pool_kernel_size, self.scale_factor)
        return x