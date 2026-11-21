import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused x * hardswish(x)
CUDA_CODE = r"""
#include <cuda_runtime.h>
__global__ void x_hardswish_kernel(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        // hardswish(val) = val * ReLU6(val + 3) / 6
        // ReLU6(y) = min(6.0f, max(0.0f, y))
        float hsw = val * fminf(6.0f, fmaxf(0.0f, val + 3.0f)) / 6.0f;
        out[idx] = val * hsw;
    }
}
"""

# C++ wrapper for the CUDA kernel
CPP_CODE = r"""
#include <torch/extension.h>

torch::Tensor x_hardswish(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n == 0) return out;

    int block = 256;
    int grid = (n + block - 1) / block;
    x_hardswish_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

# Compile and load the inline extension
_custom_ops = load_inline(
    name='custom_x_hardswish',
    cpp_sources=CPP_CODE,
    cuda_sources=CUDA_CODE,
    functions=['x_hardswish'],
    extra_cflags=['-O3'],
    extra_cuda_cflags=['-O3'],
    with_cuda=True
)

def x_hardswish_fn(x):
    return _custom_ops.x_hardswish(x)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies a fused x * HardSwish activation via custom CUDA.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after fused activation.
        """
        x = self.conv_transpose(x)
        x = x + add_input
        x = x_hardswish_fn(x)
        return x
