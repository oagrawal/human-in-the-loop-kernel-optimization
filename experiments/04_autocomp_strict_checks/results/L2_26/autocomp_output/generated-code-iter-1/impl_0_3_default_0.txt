import torch
import torch.nn as nn
import torch.utils.cpp_extension as cpp_ext

# CUDA kernel source: Fused add + custom hardswish multiplication
cuda_sources = r"""
__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < total_elements; i += stride) {
        float val = x[i] + add_input[i];
        
        // ReLU6(val + 3) = clamp(val + 3, 0.0, 6.0)
        float clamp_val = fminf(6.0f, fmaxf(0.0f, val + 3.0f));
        
        // hardswish(val) = val * clamp_val / 6.0
        // We need: val * hardswish(val) = val * val * clamp_val / 6.0
        float hw = val * clamp_val * 0.16666666666666666f; // 1/6
        out[i] = val * hw;
    }
}
"""

# C++ wrapper source: PyTorch extension interface
cpp_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

extern __global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int total_elements);

void fused_add_hardswish_mul(const at::Tensor& x, const at::Tensor& add_input, at::Tensor& out) {
    int total_elements = x.numel();
    int block = 256;
    int grid = (total_elements + block - 1) / block;
    
    fused_add_hardswish_mul_kernel<<<grid, block>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        out.data_ptr<float>(), 
        total_elements
    );
}
"""

class ModelNew(nn.Module):
    """
    Optimized ModelNew with fused CUDA add + custom HardSwish multiplication.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Preserved for semantic equivalence with original signature
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
        # Load inline CUDA extension for the fused element-wise operation
        self._ext = cpp_ext.load_inline(
            name='fused_act_ext',
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=['fused_add_hardswish_mul'],
            extra_cuda_cflags=['-arch=sm_80'],  # Optimized for NVIDIA A100
            verbose=False
        )

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        
        # Ensure memory layout is optimal for the fused kernel
        x = x.contiguous()
        add_input = add_input.contiguous().to(x.device)
        
        # Allocate output tensor
        out = torch.empty_like(x)
        
        # Execute fused CUDA kernel
        self._ext.fused_add_hardswish_mul(x, add_input, out)
        
        return out
