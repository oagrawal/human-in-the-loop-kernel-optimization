import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel with fused bias addition, add_input, and hardswish, optimized for channels_last_3d memory format
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector_types.h>

__device__ __forceinline__ float compute_fused_val(float val) {
    float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
    return val * val * relu6 * (1.0f / 6.0f);
}

__global__ void fused_add_hardswish_bias_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    const float* __restrict__ add_input,
    float* __restrict__ output,
    int64_t N,
    int C) {

    // Using int64_t for indexing to safely handle large tensor sizes
    int64_t idx = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) * 4;

    if (idx + 3 < N) {
        // Vectorized load using float4 for memory throughput
        float4 conv_val = reinterpret_cast<const float4*>(conv_out + idx)[0];
        float4 add_val = reinterpret_cast<const float4*>(add_input + idx)[0];
        
        float4 out_val;
        
        // Broadcasted bias access using i % C. 
        // Given that 'bias' is small (C elements), it will be efficiently cached.
        out_val.x = compute_fused_val(conv_val.x + bias[(idx + 0) % C] + add_val.x);
        out_val.y = compute_fused_val(conv_val.y + bias[(idx + 1) % C] + add_val.y);
        out_val.z = compute_fused_val(conv_val.z + bias[(idx + 2) % C] + add_val.z);
        out_val.w = compute_fused_val(conv_val.w + bias[(idx + 3) % C] + add_val.w);
        
        reinterpret_cast<float4*>(output + idx)[0] = out_val;
    } else {
        // Handle remainder for non-multiple-of-4 sizes
        for (int64_t i = idx; i < N; ++i) {
            output[i] = compute_fused_val(conv_out[i] + bias[i % C] + add_input[i]);
        }
    }
}

torch::Tensor fused_add_hardswish_bias_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor bias, int C) {
    auto output = torch::empty_like(conv_out);
    int64_t N = conv_out.numel();
    
    const int threads = 256;
    const int64_t blocks = (N / 4 + threads - 1) / threads;
    
    fused_add_hardswish_bias_kernel<<<blocks, threads>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C);
        
    return output;
}
"""

cpp_source = "torch::Tensor fused_add_hardswish_bias_cuda(torch::Tensor conv_out, torch::Tensor add_input, torch::Tensor bias, int C);"

# Compile the inline CUDA kernel
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_bias_cuda'],
    with_cuda=True,
    extra_cuda_cflags=['-O3', '-use_fast_math'],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.out_channels = out_channels
        # Disable bias in ConvTranspose3d to handle it in our custom kernel (reduces memory passes)
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, 
            padding=padding, output_padding=output_padding, bias=False
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        # Convert to channels_last_3d to enable more efficient layout in memory
        x = x.to(memory_format=torch.channels_last_3d)
        
        # Convolve
        x = self.conv_transpose(x)
        
        # Ensure both tensors are memory-contiguous and in channels_last_3d for our kernel
        x = x.contiguous(memory_format=torch.channels_last_3d)
        add_input = add_input.to(memory_format=torch.channels_last_3d).contiguous(memory_format=torch.channels_last_3d)
        
        # Perform fused bias addition, elementwise add, and hardswish in one kernel
        return fused_ops.fused_add_hardswish_bias_cuda(x, add_input, self.bias.view(-1), self.out_channels)

def get_inputs():
    batch_size = 128
    in_channels = 32
    out_channels = 64
    D, H, W = 16, 16, 16
    stride = 2
    return [torch.rand(batch_size, in_channels, D, H, W).cuda(), 
            torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride).cuda()]

def get_init_inputs():
    in_channels = 32
    out_channels = 64
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (out_channels, 1, 1, 1, 1)
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
