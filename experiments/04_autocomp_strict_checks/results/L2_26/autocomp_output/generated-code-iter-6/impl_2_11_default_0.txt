import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_hardswish_mul_kernel(float* out, const float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        // HardSwish(x) = x * relu6(x + 3) / 6
        // Compute out = x * HardSwish(x) in a single pass
        float relu6 = fmaxf(0.0f, fminf(val + 3.0f, 6.0f));
        float hardswish = val * relu6 * (1.0f / 6.0f);
        out[idx] = val * hardswish;
    }
}

torch::Tensor fused_hardswish_mul(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;
    
    fused_hardswish_mul_kernel<<<grid_size, block_size, 0, at::cuda::getCurrentCUDAStream()>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), n);
    return out;
}
"""

cpp_source = ""

# Compile and load the fused CUDA kernel
fused_kernel = load_inline(
    name='fused_hardswish_mul',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_hardswish_mul'],
    extra_cuda_cflags=['-O2']
)


class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies a fused HardSwish-multiplication activation.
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
        # Replace two sequential PyTorch ops with a single fused CUDA kernel call
        x = fused_kernel.fused_hardswish_mul(x)
        return x


# Helper functions for benchmarking (kept for compatibility)
batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W), torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
