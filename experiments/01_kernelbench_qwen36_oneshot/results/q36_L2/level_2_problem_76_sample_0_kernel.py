import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_gemm_bias_relu_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int batch_size,
    int in_features,
    int out_features)
{
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (batch_idx < batch_size && out_idx < out_features) {
        float sum = 0.0f;
        const float* x_row = x + batch_idx * in_features;
        const float* w_col = weight + out_idx * in_features;
        
        for (int k = 0; k < in_features; ++k) {
            sum += x_row[k] * w_col[k];
        }
        sum += bias[out_idx];
        sum = sum > 0.0f ? sum : 0.0f;
        out[batch_idx * out_features + out_idx] = sum;
    }
}

torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = weight.size(0);
    
    auto out = torch::empty({batch_size, out_features}, x.options());
    
    const int block_size_x = 256;
    const int block_size_y = 1;
    
    dim3 block(block_size_x, block_size_y);
    dim3 grid((out_features + block_size_x - 1) / block_size_x, batch_size);
    
    fused_gemm_bias_relu_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );
    
    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_gemm_bias_relu_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_bias_relu_cuda(x, self.weight, self.bias)