import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel with vectorization optimization
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish_op(float val) {
    // HardSwish definition: x * min(max(x + 3, 0), 6) / 6
    float relu6 = fminf(fmaxf(val + 3.0f, 0.0f), 6.0f);
    return val * relu6 / 6.0f;
}

__global__ void fused_add_hardswish_kernel(const float* __restrict__ x, const float* __restrict__ add_input, float* __restrict__ output, size_t n) {
    // We process 4 floats per thread using float4 vector instructions to maximize bandwidth
    size_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (i + 3 < n) {
        // Use reinterpret_cast for vectorized load
        float4 x_vec = *reinterpret_cast<const float4*>(&x[i]);
        float4 add_vec = *reinterpret_cast<const float4*>(&add_input[i]);
        
        float4 out_vec;
        out_vec.x = hardswish_op(x_vec.x + add_vec.x);
        out_vec.y = hardswish_op(x_vec.y + add_vec.y);
        out_vec.z = hardswish_op(x_vec.z + add_vec.z);
        out_vec.w = hardswish_op(x_vec.w + add_vec.w);
        
        *reinterpret_cast<float4*>(&output[i]) = out_vec;
    } else {
        // Handle remainder for non-multiple-of-4 sizes
        for (size_t j = i; j < n; ++j) {
            output[j] = hardswish_op(x[j] + add_input[j]);
        }
    }
}

void fused_add_hardswish_launcher(const torch::Tensor& x, const torch::Tensor& add_input, torch::Tensor& output) {
    const size_t n = x.numel();
    if (n == 0) return;
    
    const int threads = 256;
    // We process 4 floats per thread, so we calculate total blocks accordingly
    const int blocks = ((n + 3) / 4 + threads - 1) / threads;
    
    fused_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), 
        add_input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        n
    );
}
"""

cpp_source = """
void fused_add_hardswish_launcher(const torch::Tensor& x, const torch::Tensor& add_input, torch::Tensor& output);
"""

# Compile the inline CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['fused_add_hardswish_launcher'],
    with_cuda=True,
    extra_cuda_cflags=['-O3']
)

class ModelNew(nn.Module):
    """
    ModelNew optimized by fusing the addition and HardSwish operations into a single CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        
        # Ensure contiguous memory for efficient flattened access in the CUDA kernel
        x = x.contiguous()
        add_input = add_input.contiguous()
        
        # Prepare output tensor
        output = torch.empty_like(x)
        
        # Call the fused kernel
        fused_ops.fused_add_hardswish_launcher(x, add_input, output)
        
        return output
