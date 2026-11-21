import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel with vectorized memory access (float4)
cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_add_hardswish_mul_kernel(const float* x, const float* add_input, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Vectorized processing for 4 elements per iteration
    int vec_n = n / 4;
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    const float4* add_vec = reinterpret_cast<const float4*>(add_input);
    float4* out_vec = reinterpret_cast<float4*>(out);
    
    for (int idx = i; idx < vec_n; idx += stride) {
        float4 x4 = x_vec[idx];
        float4 add4 = add_vec[idx];
        
        float4 z4;
        z4.x = x4.x + add4.x;
        z4.y = x4.y + add4.y;
        z4.z = x4.z + add4.z;
        z4.w = x4.w + add4.w;
        
        // HardSwish(z) = z * max(0, z + 3) / 6
        // Output = z * HardSwish(z) = z^2 * max(0, z + 3) / 6
        float4 hw4;
        hw4.x = z4.x * fmaxf(0.0f, z4.x + 3.0f) / 6.0f;
        hw4.y = z4.y * fmaxf(0.0f, z4.y + 3.0f) / 6.0f;
        hw4.z = z4.z * fmaxf(0.0f, z4.z + 3.0f) / 6.0f;
        hw4.w = z4.w * fmaxf(0.0f, z4.w + 3.0f) / 6.0f;
        
        float4 out4;
        out4.x = z4.x * hw4.x;
        out4.y = z4.y * hw4.y;
        out4.z = z4.z * hw4.z;
        out4.w = z4.w * hw4.w;
        
        out_vec[idx] = out4;
    }
    
    // Handle remaining elements
    for (int idx = vec_n * 4 + i; idx < n; idx += stride) {
        float z = x[idx] + add_input[idx];
        float hw = z * fmaxf(0.0f, z + 3.0f) / 6.0f;
        out[idx] = z * hw;
    }
}

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n == 0) return out;

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    fused_add_hardswish_mul_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), n
    );
    return out;
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input);
"""

# Compile the fused extension inline
fused_ops = torch.utils.cpp_extension.load_inline(
    name='fused_elementwise',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_add_hardswish_mul'],
    verbose=False,
    extra_cuda_cflags=['-O3', '-arch=sm_80']
)

class FusedElementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, add_input):
        return fused_ops.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, grad_output

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = FusedElementwise.apply(x, add_input)
        return x
