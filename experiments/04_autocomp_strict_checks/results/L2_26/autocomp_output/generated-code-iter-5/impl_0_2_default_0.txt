import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel optimized with built-in primitive functions
cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_add_hardswish_mul_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Precompute inverse of 6 using fast divide primitive
    const float inv6 = __fdividef(1.0f, 6.0f);
    
    for (int idx = i; idx < n; idx += stride) {
        // Use __fadd for faster FP32 addition
        float z = __fadd(x[idx], add_input[idx]);
        
        // Use __fmaxf and __fadd for activation computation
        // hw = z * max(0, z + 3) / 6
        float hw = __fmul(z, __fmaxf(0.0f, __fadd(z, 3.0f))) * inv6;
        
        // Use __fmul for final multiplication
        out[idx] = __fmul(z, hw);
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n == 0) return out;

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    fused_add_hardswish_mul_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), n
    );
    return out;
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input);
"""

# Compile the fused extension inline
fused_ops = torch.utils.cpp_extension.load_inline(
    name='fused_elementwise',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul'],
    verbose=False,
    extra_cflags=[''],
    extra_ldflags=[''],
    extra_cuda_cflags=['-O3', '-arch=sm_80']
)

class FusedElementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        return fused_ops.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, grad_output

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized by fusing the addition and activation into a single CUDA kernel using built-in primitive functions.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D', H', W').
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D', H', W') after fused addition and HardSwish activation.
        """
        x = self.conv_transpose(x)
        x = FusedElementwise.apply(x, add_input)
        return x
