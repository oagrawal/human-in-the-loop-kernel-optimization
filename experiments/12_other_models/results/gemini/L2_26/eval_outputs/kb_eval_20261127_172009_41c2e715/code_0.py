import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA and C++ source code for the fused operation
# We use float4 for vectorized memory access to fully utilize the A100 memory bandwidth.
# The bias is fused directly, eliminating a separate kernel call and avoiding extra global memory roundtrips.
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ add_input, 
    const float* __restrict__ bias, 
    float* __restrict__ output, 
    int n, 
    int out_channels
) {
    // Each thread processes 4 elements (1 float4)
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        // Vectorized load
        float4 x_vec = *reinterpret_cast<const float4*>(&x[idx]);
        float4 add_vec = *reinterpret_cast<const float4*>(&add_input[idx]);
        float4 out_vec;
        
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float val_x = (i == 0) ? x_vec.x : (i == 1) ? x_vec.y : (i == 2) ? x_vec.z : x_vec.w;
            float val_add = (i == 0) ? add_vec.x : (i == 1) ? add_vec.y : (i == 2) ? add_vec.z : add_vec.w;
            
            // Bias in channels_last_3d format (N, D, H, W, C) implies broadcasting 
            // the bias parameter of shape (C) across spatial dimensions. 
            // The channel index is effectively global_idx % out_channels.
            float b = bias[(idx + i) % out_channels];
            
            // Fused Operation: Output = (x + add_input + bias) * HardSwish(x + add_input + bias)
            // HardSwish(z) = z * clamp(z + 3, 0, 6) / 6
            float z = val_x + val_add + b;
            float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
            float res = z * z * clamped / 6.0f;
            
            if (i == 0) out_vec.x = res;
            else if (i == 1) out_vec.y = res;
            else if (i == 2) out_vec.z = res;
            else out_vec.w = res;
        }
        // Vectorized store
        *reinterpret_cast<float4*>(&output[idx]) = out_vec;
    } else {
        // Tail handling for remaining elements (if n is not divisible by 4)
        for (int i = idx; i < n; ++i) {
            float z = x[i] + add_input[i] + bias[i % out_channels];
            float clamped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
            output[i] = z * z * clamped / 6.0f;
        }
    }
}

void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output, torch::Tensor bias, int out_channels) {
    int n = x.numel();
    int threads = 256;
    // Process 4 elements per thread using float4
    int blocks = (n + (threads * 4) - 1) / (threads * 4);
    
    fused_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(), 
        n,
        out_channels
    );
}
"""

cpp_source = "void fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input, torch::Tensor output, torch::Tensor bias, int out_channels);"

# Compile and load the custom kernel
fused_op = load_inline(
    name='fused_add_hardswish',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3'],
)

class ModelNew(nn.Module):
    """
    ModelNew performs 3D transposed convolution and a fused elementwise operation
    (bias addition, addition, and HardSwish activation) in a memory-efficient layout.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        
        # Set bias=False to handle it in our fused kernel, reducing extra global memory reads/writes.
        # Ensure the conv layer operates in channels_last_3d format.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding, bias=False
        ).to(memory_format=torch.channels_last_3d)
        
        # Bias parameter (size is out_channels for channel-wise broadcasting)
        self.bias = nn.Parameter(torch.randn(out_channels))
        self.out_channels = out_channels

    def forward(self, x, add_input):
        # Ensure inputs are contiguous in channels_last_3d for aligned vectorized access
        x = x.to(memory_format=torch.channels_last_3d)
        add_input = add_input.to(memory_format=torch.channels_last_3d)
        
        # Apply convolution
        x = self.conv_transpose(x)
        
        # Prepare output tensor with the same layout
        output = torch.empty_like(x, memory_format=torch.channels_last_3d)
        
        # Execute fused kernel with bias handling
        fused_op.fused_add_hardswish_cuda(x, add_input, output, self.bias, self.out_channels)
        
        return output
