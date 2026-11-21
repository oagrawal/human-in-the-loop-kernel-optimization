import torch
import torch.nn as nn
import torch.utils.cpp_extension

# Inline CUDA source for the fused add + hardswish multiplication
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx] + add_input[idx];
        // HardSwish: val * relu6(val + 3) / 6
        // relu6(y) = fminf(6.0f, fmaxf(0.0f, y))
        float hs = val * fminf(6.0f, fmaxf(0.0f, val + 3.0f)) / 6.0f;
        out[idx] = val * hs;
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous");
    TORCH_CHECK(x.sizes() == add_input.sizes(), "x and add_input must have the same shape");

    auto out = torch::empty_like(x);
    int n = x.numel();
    int block = 256;
    int grid = (n + block - 1) / block;
    
    fused_add_hardswish_mul_kernel<<<grid, block>>>(x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>
torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input);
"""

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies HardSwish activation using a fused custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, 
                                      of shape (batch_size, out_channels, D*stride, H*stride, W*stride).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D*stride, H*stride, W*stride) 
                          after fused addition and HardSwish activation.
        """
        x = self.conv_transpose(x)
        # Replace native PyTorch add + activation with a single fused CUDA kernel
        x = fused_add_hardswish_mul(x, add_input)
        return x

# Load the inline CUDA extension at module initialization
fused_add_hardswish_mul = torch.utils.cpp_extension.load_inline(
    name='fused_add_hardswish_mul',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_mul'],
    extra_cuda_cflags=['-O2']
)

# --- Evaluation Helpers (Unchanged) ---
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
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(), 
            torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
