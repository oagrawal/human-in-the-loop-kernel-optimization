import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused ReLU + HardSwish
fused_activation_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_relu_hardswish_kernel(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        if (val <= 0.0f) {
            out[idx] = 0.0f;
        } else if (val <= 3.0f) {
            out[idx] = val * (val + 3.0f) / 6.0f;
        } else {
            out[idx] = val;
        }
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n == 0) return out;
    
    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    
    fused_relu_hardswish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

fused_activation_cpp_source = (
    "torch::Tensor fused_activation_cuda(torch::Tensor x);"
)

# Compile the inline CUDA code for fused activation
fused_activation = load_inline(
    name="fused_activation",
    cpp_sources=fused_activation_cpp_source,
    cuda_sources=fused_activation_source,
    functions=["fused_activation_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused_act = fused_activation

    def forward(self, x):
        x = self.conv(x)
        x = self.fused_act.fused_activation_cuda(x)
        return x