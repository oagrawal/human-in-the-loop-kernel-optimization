import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for fused operations
fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* x, const float* sum_tensor, float* out, int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * D * H * W;
    
    if (idx >= total_elements) {
        return;
    }
    
    // Calculate coordinates from linear index
    int w = idx % W;
    int h = (idx / W) % H;
    int d = (idx / (W * H)) % D;
    int c = (idx / (W * H * D)) % C;
    int b = idx / (W * H * D * C);
    
    // Fetch input value
    float val = x[idx];
    
    // 1. LeakyReLU (negative_slope=0.2)
    val = (val > 0.0f) ? val : 0.2f * val;
    
    // 2. Add sum_tensor (broadcasting)
    val = val + sum_tensor[c];
    
    // 3. Clamp (min=-1.0, max=1.0)
    val = (val > 1.0f) ? 1.0f : (val < -1.0f) ? -1.0f : val;
    
    // 4. GELU activation (tanh approximation)
    float x2 = val * val;
    float x3 = x2 * val;
    float gelu_val = 0.5f * val * (1.0f + tanhf(0.79788456f * (val + 0.044715f * x3)));
    
    // Store result
    out[idx] = gelu_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor sum_tensor) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    
    auto out = torch::zeros_like(x);
    
    int total_elements = B * C * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, D, H, W
    );
    
    return out;
}
"""

fused_ops_cpp_source = (
    "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor sum_tensor);"
)

# Compile the inline CUDA code for fused operations
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv(x)
        x = self.fused_ops.fused_ops_cuda(x, self.sum_tensor)
        return x


def get_inputs():
    batch_size = 128
    in_channels = 8
    depth, height, width = 16, 64, 64
    return [torch.rand(batch_size, in_channels, depth, height, width)]


def get_init_inputs():
    in_channels = 8
    out_channels = 64
    kernel_size = 3
    sum_tensor_shape = (out_channels, 1, 1, 1)
    return [in_channels, out_channels, kernel_size, sum_tensor_shape]