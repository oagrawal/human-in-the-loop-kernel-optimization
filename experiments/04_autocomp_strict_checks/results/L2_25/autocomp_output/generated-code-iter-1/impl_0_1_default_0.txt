import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel: fuses channel-wise min and double tanh into a single pass
cuda_sources = """
#include <cuda_runtime.h>

__global__ void min_tanh_kernel(const float* __restrict__ x, float* __restrict__ y, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * H * W;
    
    if (idx < total_elements) {
        int b = idx / (H * W);
        int hw = idx % (H * W);
        int h = hw / W;
        int w = hw % W;

        // Compute channel-wise minimum
        // Access pattern: strided over C, which is acceptable for small C and helps keep registers efficient
        float min_val = x[b * C * H * W + h * W + w];
        int c_stride = H * W;
        for (int c = 1; c < C; ++c) {
            float val = x[b * C * H * W + c * c_stride + h * W + w];
            if (val < min_val) min_val = val;
        }

        // Apply tanh twice
        float t1 = tanhf(min_val);
        float t2 = tanhf(t1);
        y[idx] = t2;
    }
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor min_tanh_op(torch::Tensor x) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    // Ensure contiguous memory layout for predictable indexing
    x = x.contiguous();
    auto y = torch::empty({B, 1, H, W}, x.options());

    // Configure execution parameters
    int block = 256;
    int grid = (B * H * W + block - 1) / block;

    // Launch fused kernel
    min_tanh_kernel<<<grid, block>>>(x.data_ptr<float>(), y.data_ptr<float>(), B, C, H, W);
    cudaDeviceSynchronize();
    return y;
}
"""

# Load the inline CUDA module
_min_tanh_module = load_inline(
    name='min_tanh_inline',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['min_tanh_op'],
    extra_cuda_cflags=['-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, applies minimum operation, Tanh, and another Tanh.
    Optimized by fusing the reduction and activations into a single inline CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # Replace sequential torch.min + tanh(tanh()) with fused inline CUDA operation
        x = _min_tanh_module.min_tanh_op(x)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
