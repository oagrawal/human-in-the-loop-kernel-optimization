import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel that fuses Linear, Min, and Sub operations
fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_linear_min_sub_kernel(
    const float* x, 
    const float* w, 
    const float* b, 
    float* out, 
    int batch_size, 
    int in_features, 
    int out_features, 
    float constant) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int batch_idx = idx / out_features;
        int out_idx = idx % out_features;

        float sum = 0.0f;
        const float* x_row = x + batch_idx * in_features;
        const float* w_col = w + out_idx * in_features;

        // Compute dot product
        for (int k = 0; k < in_features; ++k) {
            sum += x_row[k] * w_col[k];
        }

        // Add bias
        sum += b[out_idx];

        // Apply min(constant) and subtract constant
        // Equivalent to min(sum, constant) - constant
        float val = fminf(sum, constant);
        out[idx] = val - constant;
    }
}

torch::Tensor fused_linear_min_sub_cuda(
    torch::Tensor x, 
    torch::Tensor w, 
    torch::Tensor b, 
    float constant) 
{
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = w.size(0);

    auto out = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int num_blocks = (batch_size * out_features + block_size - 1) / block_size;

    fused_linear_min_sub_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), 
        w.data_ptr<float>(), 
        b.data_ptr<float>(), 
        out.data_ptr<float>(), 
        batch_size, 
        in_features, 
        out_features, 
        constant
    );

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_linear_min_sub_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, float constant);"
)

# Compile the inline CUDA code
fused_op = load_inline(
    name="fused_linear_min_sub",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_linear_min_sub_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Optimized model that fuses Linear, Min, and Sub operations into a single CUDA kernel.
    This reduces memory traffic by eliminating intermediate tensor writes/reads.
    """
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        self.linear_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear_bias = nn.Parameter(torch.zeros(out_features))
        self.constant = nn.Parameter(torch.tensor(constant))
        self.fused_op = fused_op

    def forward(self, x):
        # Use the custom fused CUDA operator
        return self.fused_op.fused_linear_min_sub_cuda(
            x, 
            self.linear_weight, 
            self.linear_bias, 
            self.constant.item()
        )