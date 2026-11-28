import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Global variable to hold the compiled CUDA module
_fused_module = None

def _get_fused_module():
    global _fused_module
    if _fused_module is None:
        # CUDA source for fused Add + HardSwish
        # HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
        # Fusion logic: y = (x + add_input) * HardSwish(x + add_input)
        cuda_source = """
        #include <torch/extension.h>
        #include <cuda_runtime.h>
        #include <cuda.h>

        __global__ void fused_add_hardswish_kernel(float* x, const float* add_input, int N) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < N) {
                // Perform element-wise addition
                float val = x[idx] + add_input[idx];
                
                // HardSwish activation logic: 
                // Formula: x * min(max(x + 3, 0), 6) / 6
                // Since we are computing x * HardSwish(x), the formula is:
                // val * (val * min(max(val + 3, 0), 6) / 6)
                
                float clamped = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
                float h_val = (val * clamped) / 6.0f;
                
                x[idx] = val * h_val;
            }
        }

        void launch_fused_kernel(torch::Tensor x, torch::Tensor add_input) {
            int N = x.numel();
            const int block_size = 256;
            const int num_blocks = (N + block_size - 1) / block_size;
            
            fused_add_hardswish_kernel<<<num_blocks, block_size>>>(
                x.data_ptr<float>(), 
                add_input.data_ptr<float>(), 
                N
            );
        }
        """
        
        cpp_source = "void launch_fused_kernel(torch::Tensor x, torch::Tensor add_input);"
        
        _fused_module = load_inline(
            name='fused_add_hardswish_kernel',
            cpp_sources=cpp_source,
            cuda_sources=cuda_source,
            functions=['launch_fused_kernel'],
            extra_cuda_cflags=['-O3'],
            with_cuda=True,
            verbose=False,
        )
    return _fused_module

class ModelNew(nn.Module):
    """
    ModelNew performs 3D transposed convolution followed by a fused 
    Add-HardSwish operation using a custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # bias is unused in forward but initialized to preserve original architecture
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor.
            add_input (torch.Tensor): Tensor to add.
        Returns:
            torch.Tensor: Output tensor after fused addition and HardSwish.
        """
        # 1. Execute convolution
        x = self.conv_transpose(x)
        
        # 2. Ensure contiguity for the custom kernel
        # This is a safe guard to ensure pointer arithmetic in CUDA is linear
        x = x.contiguous()
        add_input = add_input.contiguous()
        
        # 3. Call fused CUDA kernel (Add + HardSwish)
        # This replaces: x = x + add_input; x = x * F.hardswish(x)
        # The operation is done in-place on x
        _get_fused_module().launch_fused_kernel(x, add_input)
        
        return x

# Input generator functions required for validation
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
