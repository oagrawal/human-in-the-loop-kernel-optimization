import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fusing multiplication, LeakyReLU, and GELU
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_mul_lrelu_gelu_kernel(const float* x, const float* multiplier, float* out, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * H * W;
    if (idx < total) {
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int b = idx / (W * H * C);
        
        float val = x[idx];
        val *= multiplier[c];
        
        // LeakyReLU (negative_slope=0.01)
        if (val < 0.0f) val *= 0.01f;
        
        // GELU approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
        float x_val = val;
        float sqrt_2_over_pi = 0.7978845608028654f;
        float coeff = 0.044715f;
        float tanh_arg = sqrt_2_over_pi * (x_val + coeff * x_val * x_val * x_val);
        float tanh_val = tanhf(tanh_arg);
        float gelu_val = 0.5f * x_val * (1.0f + tanh_val);
        
        out[idx] = gelu_val;
    }
}

torch::Tensor fused_mul_lrelu_gelu_cuda(torch::Tensor x, torch::Tensor multiplier) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto out = torch::empty_like(x);
    
    int block_size = 256;
    int total = B * C * H * W;
    int num_blocks = (total + block_size - 1) / block_size;
    
    fused_mul_lrelu_gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), multiplier.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W);
    
    return out;
}
"""

cpp_source = "torch::Tensor fused_mul_lrelu_gelu_cuda(torch::Tensor x, torch::Tensor multiplier);"

# Compile the inline CUDA code for the fused operation
fused_op = load_inline(
    name="fused_mul_lrelu_gelu",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_mul_lrelu_gelu_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.fused_op = fused_op

    def forward(self, x):
        x = self.conv(x)
        x = self.fused_op.fused_mul_lrelu_gelu_cuda(x, self.multiplier)
        return x