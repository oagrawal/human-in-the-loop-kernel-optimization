import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA and C++ source code for the fused operation
# The kernel performs fused element-wise addition and HardSwish activation,
# which is memory-bound. We use float4 vectorization to maximize memory bandwidth.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Vectorized fused_add_hardswish_kernel
// __launch_bounds__ helps the compiler optimize register usage for the given block size
__global__ __launch_bounds__(256) void fused_add_hardswish_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ add_input, 
    float* __restrict__ output, 
    int n) 
{
    int base_idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    // Process 4 elements at a time using float4 for vectorized memory access
    if (base_idx + 4 <= n) {
        float4 x_vec = *reinterpret_cast<const float4*>(&x[base_idx]);
        float4 add_vec = *reinterpret_cast<const float4*>(&add_input[base_idx]);
        
        float4 out_vec;
        float* out_ptr = reinterpret_cast<float*>(&out_vec);
        const float* x_ptr = reinterpret_cast<const float*>(&x_vec);
        const float* add_ptr = reinterpret_cast<const float*>(&add_vec);
        
        #pragma unroll
        for(int i = 0; i < 4; ++i) {
            float z = x_ptr[i] + add_ptr[i];
            // HardSwish(z) = z * clamp(z + 3, 0, 6) / 6
            // Fused Output = z * HardSwish(z) = z * z * clamp(z + 3, 0, 6) / 6
            // Optimized: use 1.0f/6.0f multiplier instead of division
            float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
            out_ptr[i] = z * z * clamped * 0.16666666666666666f;
        }
        *reinterpret_cast<float4*>(&output[base_idx]) = out_vec;
    } else {
        // Cleanup loop for remainder elements
        for (int i = base_idx; i < n; ++i) {
            float z = x[i] + add_input[i];
            float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
            output[i] = z * z * clamped * 0.16666666666666666f;
        }
    }
}

void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output) {
    int n = x.numel();
    int threads = 256;
    // Number of blocks calculated for 4 elements per thread
    int blocks = ((n + 3) / 4 + threads - 1) / threads;
    
    fused_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
}
"""

cpp_source = "void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output);"

# Compile and load the custom kernel
fused_op = load_inline(
    name='fused_add_hardswish_vec',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math'],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        # Ensure the convolution layer is ready for channels_last_3d memory format
        self.conv_transpose.to(memory_format=torch.channels_last_3d)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        # Memory Layout Optimization:
        # Enforce channels_last_3d (NHWC equivalent for 3D) for both input and convolution,
        # which optimizes Tensor Core usage on modern GPUs (like A100).
        x = x.to(memory_format=torch.channels_last_3d)
        x = self.conv_transpose(x)
        
        # Ensure tensors are contiguous in channels_last_3d format before the custom kernel.
        # This guarantees aligned memory access for our vectorized float4 loads.
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add_input = add_input.to(memory_format=torch.channels_last_3d).contiguous(memory_format=torch.channels_last_3d)
        
        # Prepare output tensor in channels_last_3d format
        output = torch.empty_like(x, memory_format=torch.channels_last_3d)
        
        # Execute the fused, vectorized kernel
        fused_op.fused_add_hardswish_cuda(x, add_input, output)
        
        return output

# Helper functions for evaluation
def get_inputs():
    # Setup consistent with original implementation
    batch_size = 128
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 16, 16
    stride = 2
    return [
        torch.rand(batch_size, in_channels, D, H, W).cuda(), 
        torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()
    ]

def get_init_inputs():
    return [32, 64, 3, 2, 1, 1, (64, 1, 1, 1, 1)]
