import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA source for the fused element-wise operation
cuda_sources = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish(float x) {
    // Equivalent to torch.nn.functional.hardswish(x)
    return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

__global__ void fused_add_hardswish_mul_kernel(
    const float* __restrict__ x,
    const float* __restrict__ add_input,
    float* __restrict__ out,
    int64_t total_elements) {
    
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float val = x[idx] + add_input[idx];
        out[idx] = val * hardswish(val);
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int64_t total_elements = x.numel();
    if (total_elements == 0) return out;
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_add_hardswish_mul_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        total_elements
    );
    return out;
}
"""

# Minimal C++ source required by load_inline
cpp_sources = """
#include <torch/extension.h>
"""

# Load the custom extension
fused_ops = torch.utils.cpp_extension.load_inline(
    name="fused_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3"],
    is_python_module=False,
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies a fused x * HardSwish activation using optimized CUDA C++.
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
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
        """
        x = self.conv_transpose(x)
        # Replace separate add and activation kernels with a single optimized CUDA kernel
        x = fused_ops.fused_add_hardswish_mul(x, add_input)
        return x
