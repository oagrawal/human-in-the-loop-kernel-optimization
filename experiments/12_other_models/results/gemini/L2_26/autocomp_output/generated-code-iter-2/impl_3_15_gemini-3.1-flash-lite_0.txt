import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA source code with vectorized access for better memory bandwidth usage.
# The operation is fusing:
# 1. Addition: val = x + add_input
# 2. Hardswish: out = val * HardSwish(val)
# Where HardSwish(val) = val * clamp(val + 3, 0, 6) / 6
# This reduces memory traffic by reading x and add_input once, and writing output once.

cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>

// Fused kernel for (x + add_input) * HardSwish(x + add_input)
// Using float4 for vectorized memory access to increase throughput on A100.
// __restrict__ is used to tell the compiler that the memory regions do not overlap,
// allowing for more aggressive optimization.
__global__ void fused_add_hardswish_kernel(const float* __restrict__ x, 
                                           const float* __restrict__ add_input, 
                                           float* __restrict__ output, 
                                           int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Process 4 elements at once for better memory coalescing
    int vec_idx = idx * 4;
    if (vec_idx + 3 < n) {
        float4 x_vec = reinterpret_cast<const float4*>(x)[idx];
        float4 add_vec = reinterpret_cast<const float4*>(add_input)[idx];
        float4 out_vec;

        // Process each of the 4 components
        float vals[4] = {x_vec.x + add_vec.x, x_vec.y + add_vec.y, x_vec.z + add_vec.z, x_vec.w + add_vec.w};
        float results[4];

        for(int i = 0; i < 4; ++i) {
            float val = vals[i];
            // Hardswish(val) = val * clamp(val + 3, 0, 6) / 6
            // Calculation: val * Hardswish(val) => val * (val * clamp(val + 3, 0, 6) / 6)
            float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
            results[i] = val * (val * relu6 / 6.0f);
        }

        out_vec.x = results[0];
        out_vec.y = results[1];
        out_vec.z = results[2];
        out_vec.w = results[3];
        
        reinterpret_cast<float4*>(output)[idx] = out_vec;
    } else {
        // Handle remainder for non-divisible by 4 sizes
        for (int i = vec_idx; i < n; ++i) {
            float val = x[i] + add_input[i];
            float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
            output[i] = val * (val * relu6 / 6.0f);
        }
    }
}

void fused_add_hardswish_kernel_launcher(torch::Tensor x, torch::Tensor add_input, torch::Tensor output) {
    int n = x.numel();
    // We process 4 floats per thread, so we reduce grid size accordingly
    const int block_size = 256;
    const int grid_size = (n / 4 + block_size - 1) / block_size;
    
    fused_add_hardswish_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
}
"""

cpp_source = "void fused_add_hardswish_kernel_launcher(torch::Tensor x, torch::Tensor add_input, torch::Tensor output);"

# Compile the inline CUDA code. 
# --use_fast_math enables faster approximations for floating point operations (like div) 
# which is acceptable for Hardswish.
fused_op_module = load_inline(
    name='fused_add_hardswish',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_kernel_launcher'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, 
    and applies HardSwish activation, using a fused CUDA kernel for optimal performance.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Maintaining parameter to ensure structural equivalence, although it remains unused
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        Returns:
            torch.Tensor: Output tensor.
        """
        # Execute convolution
        x = self.conv_transpose(x)
        
        # Prepare output tensor
        output = torch.empty_like(x)
        
        # Call the fused kernel
        # We ensure contiguity to allow float4 vectorization in the kernel
        fused_op_module.fused_add_hardswish_kernel_launcher(x.contiguous(), add_input.contiguous(), output)
        
        return output
