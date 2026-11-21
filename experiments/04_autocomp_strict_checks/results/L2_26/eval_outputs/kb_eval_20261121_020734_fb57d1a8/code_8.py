import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA source code for the fused addition and HardSwish kernel
cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void fused_add_hardswish_kernel(const float* __restrict__ x,
                                           const float* __restrict__ add_input,
                                           float* __restrict__ out,
                                           int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Step 1: Element-wise addition
        float val = x[idx] + add_input[idx];
        
        // Step 2: HardSwish(val) = val * relu6(val + 3) / 6
        float val_plus_3 = val + 3.0f;
        float relu6_val = fminf(fmaxf(val_plus_3, 0.0f), 6.0f);
        float hardswish_val = val * relu6_val / 6.0f;
        
        // Step 3: Final output: val * hardswish(val)
        out[idx] = val * hardswish_val;
    }
}

torch::Tensor fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input) {
    TORCH_CHECK(x.device().is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(add_input.device().is_cuda(), "add_input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(add_input.is_contiguous(), "add_input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(add_input.scalar_type() == torch::kFloat32, "add_input must be float32");

    auto out = torch::empty_like(x);
    int64_t num_elements = x.numel();
    
    // Optimal block size for A100 architecture
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    fused_add_hardswish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(), num_elements);
    return out;
}
"""

# C++ header/source for the wrapper function
cpp_sources = r"""
torch::Tensor fused_add_hardswish_cuda(torch::Tensor x, torch::Tensor add_input);
"""

# Compile the fused operation module with optimized flags for A100
fused_ops = torch.utils.cpp_extension.load_inline(
    name="fused_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_add_hardswish_cuda"],
    extra_cflags=["-std=c++17"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_80"],
    extra_ldflags=[""],
    verbose=True
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    Optimized by fusing the addition and activation into a single CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
        """
        x = self.conv_transpose(x)
        # Replace sequential add + activation with a single fused CUDA kernel
        x = fused_ops.fused_add_hardswish_cuda(x, add_input)
        return x
