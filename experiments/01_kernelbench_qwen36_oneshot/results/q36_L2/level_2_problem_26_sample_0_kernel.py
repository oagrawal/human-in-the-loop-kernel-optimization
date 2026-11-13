import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused addition and HardSwish multiplication
fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_add_hardswish_kernel(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float y = a[idx] + b[idx];
        // HardSwish(y) = y * max(0, min(6, y + 3)) / 6
        float hswish_y = y * fmaxf(0.0f, fminf(6.0f, y + 3.0f)) * 0.1666666667f; // 1/6
        out[idx] = y * hswish_y;
    }
}

torch::Tensor fused_add_hardswish_cuda(torch::Tensor a, torch::Tensor b) {
    auto n = a.numel();
    auto out = torch::empty_like(a);

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    fused_add_hardswish_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);

    return out;
}
"""

fused_cpp_source = (
    "torch::Tensor fused_add_hardswish_cuda(torch::Tensor a, torch::Tensor b);"
)

# Compile the inline CUDA code
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_add_hardswish_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_ops = fused_ops

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        # Use fused kernel for addition and HardSwish multiplication
        x = self.fused_ops.fused_add_hardswish_cuda(x, add_input)
        return x