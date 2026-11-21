import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_mul_kernel(
    const float* __restrict__ x,
    const float* __restrict__ add_input,
    float* __restrict__ out,
    int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Perform element-wise addition
        float val = x[idx] + add_input[idx];
        
        // Compute HardSwish(val) = val * relu6(val + 3) / 6
        float relu6_input = val + 3.0f;
        float relu6_val = relu6_input > 0.0f ? (relu6_input < 6.0f ? relu6_input : 6.0f) : 0.0f;
        float hardswish_val = val * relu6_val * 0.1666666667f; // 1/6
        
        // Final output: val * HardSwish(val)
        out[idx] = val * hardswish_val;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul(torch::Tensor x, torch::Tensor add_input) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(add_input.is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be FP32");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "add_input must be FP32");
    
    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_add_hardswish_mul_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        add_input.data_ptr<float>(),
        out.data_ptr<float>(),
        num_elements
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_hardswish_mul", &fused_add_hardswish_mul, "Fused add and hardswish mul kernel");
}
"""

# Compile the fused extension once at module initialization
fused_extension = load_inline(
    name="fused_extension",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_add_hardswish_mul"],
    extra_cuda_cflags=["-O3"],
    extra_cflags=["-O3"],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses the addition and HardSwish multiplication 
    into a single CUDA kernel to reduce launch overhead and memory bandwidth usage.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        
        # Optimization: Fuse kernels to reduce launch overhead and memory bandwidth
        # Ensure contiguous memory layout for optimal coalesced access in the custom kernel
        x = fused_extension.fused_add_hardswish_mul(x.contiguous(), add_input.contiguous())
        return x
