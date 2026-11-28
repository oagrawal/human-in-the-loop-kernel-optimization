import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for the fused operation, now optimized for channels_last_3d (NDHWC)
# and utilizing vectorized (float4) memory access for improved bandwidth utilization.
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Optimized kernel using float4 for vectorized memory access
__global__ void fuse_bias_add_hardswish_vectorized_kernel(const float* __restrict__ conv_out,
                                                         const float* __restrict__ bias,
                                                         const float* __restrict__ add_input,
                                                         float* __restrict__ output,
                                                         int64_t num_elements,
                                                         int C) {
    // Each thread processes 4 elements (1 float4 vector)
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < num_elements) {
        // Load vectorized data
        float4 conv_val = reinterpret_cast<const float4*>(conv_out)[idx / 4];
        float4 add_val = reinterpret_cast<const float4*>(add_input)[idx / 4];
        
        float vals[4] = {conv_val.x, conv_val.y, conv_val.z, conv_val.w};
        float adds[4] = {add_val.x, add_val.y, add_val.z, add_val.w};
        float outs[4];
        
        #pragma unroll
        for(int i = 0; i < 4; ++i) {
            // In channels_last_3d (NDHWC), C is the last dimension.
            int c = (idx + i) % C;
            float val = vals[i] + bias[c] + adds[i];
            
            // Hardswish definition: x * ReLU6(x + 3) / 6
            // ReLU6(x) = min(max(x + 3, 0), 6)
            float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
            
            // The original operation is (val) * hardswish(val) = val * (val * relu6 / 6.0f)
            outs[i] = val * val * (relu6 * (1.0f / 6.0f));
        }
        
        reinterpret_cast<float4*>(output)[idx / 4] = make_float4(outs[0], outs[1], outs[2], outs[3]);
    }
}

// Scalar fallback kernel for non-aligned data
__global__ void fuse_bias_add_hardswish_scalar_kernel(const float* __restrict__ conv_out,
                                                      const float* __restrict__ bias,
                                                      const float* __restrict__ add_input,
                                                      float* __restrict__ output,
                                                      int64_t num_elements,
                                                      int C) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int c = idx % C;
        float val = conv_out[idx] + bias[c] + add_input[idx];
        
        float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
        output[idx] = val * val * (relu6 * (1.0f / 6.0f));
    }
}

void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input, torch::Tensor output) {
    int64_t num_elements = conv_out.numel();
    int C = (int)conv_out.size(-1);
    
    // Check alignment for vectorized memory access (must be 16-byte aligned for float4)
    bool aligned = ((reinterpret_cast<uintptr_t>(conv_out.data_ptr<float>()) % 16 == 0) &&
                    (reinterpret_cast<uintptr_t>(add_input.data_ptr<float>()) % 16 == 0) &&
                    (reinterpret_cast<uintptr_t>(output.data_ptr<float>()) % 16 == 0));
                    
    const int threads = 256;
    
    if (aligned && (num_elements % 4 == 0)) {
        // Use vectorized kernel
        int64_t blocks = (num_elements / 4 + threads - 1) / threads;
        fuse_bias_add_hardswish_vectorized_kernel<<<blocks, threads>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            add_input.data_ptr<float>(),
            output.data_ptr<float>(),
            num_elements,
            C
        );
    } else {
        // Use scalar kernel
        int64_t blocks = (num_elements + threads - 1) / threads;
        fuse_bias_add_hardswish_scalar_kernel<<<blocks, threads>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            add_input.data_ptr<float>(),
            output.data_ptr<float>(),
            num_elements,
            C
        );
    }
}
"""

cpp_source = "void fuse_bias_add_hardswish_cuda(torch::Tensor conv_out, torch::Tensor bias, torch::Tensor add_input, torch::Tensor output);"

# JIT compile the CUDA code
# Using -O3 and --use_fast_math for maximum performance in math operations
fuse_module = load_inline(
    name='fuse_bias_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fuse_bias_add_hardswish_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '--use_fast_math']
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Enable cuDNN benchmark for optimized kernel selection
        torch.backends.cudnn.benchmark = True
        
        # ConvTranspose3d layer: bias=True to initialize weights and bias,
        # then we detach bias to handle it manually in our fused kernel.
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding,
            bias=True 
        )
        self.bias = nn.Parameter(self.conv_transpose.bias.data)
        self.conv_transpose.bias = None

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added.
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D_out, H_out, W_out).
        """
        # Convert inputs to channels_last_3d for native cuDNN support and aligned memory
        x = x.to(memory_format=torch.channels_last_3d).contiguous(memory_format=torch.channels_last_3d)
        
        # Apply conv transpose (without automatic bias addition)
        x = self.conv_transpose(x)
        
        # Ensure inputs are contiguous channels_last_3d for efficient kernel access
        add_input = add_input.to(memory_format=torch.channels_last_3d).contiguous(memory_format=torch.channels_last_3d)
        
        # Allocate output tensor in channels_last_3d
        output = torch.empty_like(x, memory_format=torch.channels_last_3d)
        
        # Apply fused CUDA kernel (bias + add + hardswish)
        fuse_module.fuse_bias_add_hardswish_cuda(x, self.bias, add_input, output)
        
        return output
