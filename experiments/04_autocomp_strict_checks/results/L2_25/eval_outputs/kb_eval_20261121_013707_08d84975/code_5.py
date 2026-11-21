import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel that performs channel-wise minimum reduction followed by two Tanh activations
cuda_sources = """
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ y, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * W;
    if (idx >= total) return;

    int hw = H * W;
    int b = idx / hw;
    int rem = idx % hw;
    int h = rem / W;
    int w = rem % W;

    // Base index for the first channel at (b, h, w)
    int base_idx = b * C * hw + h * W + w;
    
    // Find minimum across channels
    float min_val = x[base_idx];
    for (int c = 1; c < C; ++c) {
        float val = x[base_idx + c * hw];
        if (val < min_val) {
            min_val = val;
        }
    }

    // Apply tanh twice, exactly as in the original PyTorch code
    float t1 = tanhf(min_val);
    float t2 = tanhf(t1);

    y[idx] = t2;
}
"""

# C++ wrapper for the CUDA kernel
cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_min_tanh_forward_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Only float32 tensors are supported");

    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto y = torch::empty({B, 1, H, W}, x.options());

    int total = B * H * W;
    int block = 256;
    int grid = (total + block - 1) / block;

    fused_min_tanh_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), B, C, H, W
    );
    return y;
}
"""

# Load the custom extension at runtime
fused_ext = load_inline(
    name='fused_min_tanh_ext',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_min_tanh_forward_cuda'],
    extra_cuda_cflags=['-O2'],
    with_cuda=True
)

def fused_min_tanh(x):
    """Python wrapper for the fused CUDA kernel."""
    return fused_ext.fused_min_tanh_forward_cuda(x)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, applies minimum operation, Tanh, and another Tanh.
    Optimized by fusing the reduction and activation steps into a single custom CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min and torch.tanh calls with a single fused kernel
        x = fused_min_tanh(x)
        return x
