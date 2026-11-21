import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Inline CUDA C++ code for the fused activation kernel
cuda_source = r"""
#include <torch/extension.h>

__global__ void fused_hardswish_mul_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        float val = x[i];
        // HardSwish(x) = x * max(0, min(6, x+3)) / 6
        // Combined operation: out = x * HardSwish(x)
        float hs = val * fmaxf(0.0f, fminf(6.0f, val + 3.0f)) * (1.0f / 6.0f);
        out[i] = val * hs;
    }
}

torch::Tensor fused_hardswish_mul_forward(const torch::Tensor& x) {
    auto out = torch::empty_like(x, x.scalar_type());
    const int n = x.numel();
    if (n == 0) return out;
    
    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    // Clamp grid size to safe launch limits for broad compatibility
    const int max_blocks = 65535;
    const int actual_blocks = num_blocks < max_blocks ? num_blocks : max_blocks;
    
    fused_hardswish_mul_kernel<<<actual_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

cpp_source = ""

# Compile and load the custom CUDA kernel
custom_lib = load_inline(
    name="fused_hardswish_mul",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_hardswish_mul_forward"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
)


class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies a fused HardSwish multiplication activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused HardSwish multiplication activation.
        """
        x = self.conv_transpose(x)
        x = x + add_input
        
        # Ensure contiguous layout for efficient global memory coalescing in the custom kernel
        x = x.contiguous()
        
        # Replace PyTorch's element-wise hardswish multiplication with the fused CUDA kernel
        x = custom_lib.fused_hardswish_mul_forward(x)
        return x
