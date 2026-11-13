import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused post-convolution operations
# Mathematically, the sequence: add_bias -> clamp(0,1) -> mul(s) -> clamp(0,1) -> div(s)
# is equivalent to: clamp(add_bias, 0, 1/s). This fusion reduces memory bandwidth 
# and kernel launch overheads significantly.
fused_post_conv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(const float* x, const float* bias, float* out, int total_elements, int out_channels, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float val = x[idx] + bias[idx % out_channels];
        float clipped = val < 0.0f ? 0.0f : (val > max_val ? max_val : val);
        out[idx] = clipped;
    }
}

torch::Tensor fused_post_conv_cuda(torch::Tensor x, torch::Tensor bias, float max_val) {
    int total_elements = x.numel();
    int out_channels = bias.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_post_conv_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), total_elements, out_channels, max_val);
    return out;
}
"""

fused_post_conv_cpp_source = (
    "torch::Tensor fused_post_conv_cuda(torch::Tensor x, torch::Tensor bias, float max_val);"
)

# Compile the inline CUDA code for the fused post-convolution step
fused_post_conv = load_inline(
    name="fused_post_conv",
    cpp_sources=fused_post_conv_cpp_source,
    cuda_sources=fused_post_conv_source,
    functions=["fused_post_conv_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor) -> None:
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        # Replace the original sequence of bias addition, clamping, scaling, clamping, and division
        # with a single fused CUDA kernel for maximum performance.
        max_val = 1.0 / self.scaling_factor
        x = fused_post_conv.fused_post_conv_cuda(x, self.bias, max_val)
        return x