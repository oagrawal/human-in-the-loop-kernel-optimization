import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel fusing min, add, and mul operations
fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_ops_kernel(const float* x, const float* bias, float* out, int H, int W, int C, float constant, float scaling) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W * C;
    if (idx < total) {
        int w = idx % W;
        int hw = idx / W;
        int h = hw % H;
        int c = hw / H;
        
        float val = x[idx];
        if (val > constant) {
            val = constant;
        }
        val += bias[c];
        val *= scaling;
        out[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias, float constant, float scaling) {
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int total = N * C * H * W;
    
    auto out = torch::zeros_like(x);
    
    const int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), H, W, C, constant, scaling);
    
    return out;
}
"""

fused_ops_cpp = "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias, float constant, float scaling);"

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp,
    cuda_sources=fused_ops_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor
        self.fused_ops = fused_ops.fused_ops_cuda

    def forward(self, x):
        x = self.conv(x)
        # Fused operation replaces min, add, and mul to reduce memory traffic and kernel launches
        x = self.fused_ops(x, self.bias, self.constant_value, self.scaling_factor)
        return x