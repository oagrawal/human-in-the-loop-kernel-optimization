import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused activation
fused_activation_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_activation_kernel(const float* x, float* out, int size, float add_value, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        // Add value
        val += add_value;
        
        // Mish: x * tanh(log(1 + exp(x)))
        float exp_val = expf(val);
        float log_val = log1pf(exp_val);
        float mish_val = val * tanhf(log_val);
        
        // Hardtanh: clamp to [-1, 1]
        float hard_val = fmaxf(-1.0f, fminf(1.0f, mish_val));
        
        // Scale
        out[idx] = hard_val * scale;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor x, float add_value, float scale) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    
    fused_activation_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, add_value, scale);
    
    return out;
}
"""

fused_activation_cpp_source = (
    "torch::Tensor fused_activation_cuda(torch::Tensor x, float add_value, float scale);"
)

# Compile the inline CUDA code for fused activation
fused_activation = load_inline(
    name="fused_activation",
    cpp_sources=fused_activation_cpp_source,
    cuda_sources=fused_activation_source,
    functions=["fused_activation_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale) -> None:
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale
        self.fused_activation = fused_activation

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.fused_activation.fused_activation_cuda(x, self.add_value, self.scale)
        return x


batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 128  
kernel_size  = 3
stride       = 2  
padding      = 1
output_padding = 1
add_value = 0.5
scale = 2

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale]