import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source for the fused addition and HardSwish multiplication kernel
cuda_source = """
__global__ void fused_add_hardswish_mul_kernel(const float* conv_out, const float* add_input, float* out, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Fused addition
        float val = conv_out[idx] + add_input[idx];
        
        // Fused HardSwish multiplication: val * hardswish(val)
        // hardswish(val) = val * relu6(val + 3) / 6
        // relu6(x) = min(max(x, 0.0f), 6.0f)
        float hw = val * fmaxf(0.0f, fminf(val + 3.0f, 6.0f)) / 6.0f;
        
        out[idx] = val * hw;
    }
}
"""

cpp_source = "void fused_add_hardswish_mul_kernel(const float*, const float*, float*, int);"

# Compile the fused kernel inline
fused_kernel = load_inline(
    name='fused_add_hardswish_mul',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_mul_kernel'],
    with_cuda=True,
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies HardSwish activation. Uses a fused CUDA kernel for the 
    addition and activation steps to minimize memory traffic and launch overhead.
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
                                      of shape (batch_size, out_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) 
                          after HardSwish activation.
        """
        # Convolution handled by cuDNN (already optimized for Tensor Cores & memory tiling)
        conv_out = self.conv_transpose(x)
        
        total_elements = conv_out.numel()
        out = torch.empty_like(conv_out)
        
        # Configure 1D grid for coalesced global memory access
        block_dim = 256
        grid_dim = (total_elements + block_dim - 1) // block_dim
        
        # Launch fused kernel
        fused_kernel.fused_add_hardswish_mul_kernel[grid_dim, block_dim](
            conv_out, add_input, out, total_elements
        )
        
        return out

def get_inputs():
    batch_size = 128
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 16, 16
    stride = 2
    return [torch.rand(batch_size, in_channels, D, H, W), torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride)]

def get_init_inputs():
    in_channels = 32
    out_channels = 64
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (out_channels, 1, 1, 1, 1)
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
