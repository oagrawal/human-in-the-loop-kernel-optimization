import torch
import torch.nn as nn

cuda_sources = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* __restrict__ x, float* __restrict__ y, int B, int C, int H, int W) {
    int total_elements = B * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total_elements; i += stride) {
        int b = i / (H * W);
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;

        int base_idx = b * H * W + h * W + w;
        
        // Input x is (B, C, H, W), channels are contiguous in memory
        float min_val = x[base_idx]; // c = 0
        for (int c = 1; c < C; ++c) {
            float val = x[base_idx + c * H * W];
            if (val < min_val) {
                min_val = val;
            }
        }

        // Apply tanh twice as in the original code
        float t1 = tanhf(min_val);
        float t2 = tanhf(t1);

        // Output y is (B, 1, H, W)
        y[base_idx] = t2;
    }
}

void fused_min_tanh_cuda(torch::Tensor x, torch::Tensor y) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    int threads = 256;
    int blocks = (B * H * W + threads - 1) / threads;

    fused_min_tanh_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), B, C, H, W);
}
"""

cpp_sources = "void fused_min_tanh_cuda(torch::Tensor x, torch::Tensor y);"

fused_ext = torch.utils.cpp_extension.load_inline(
    name="fused_min_tanh_ext",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_min_tanh_cuda"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, applies minimum operation, Tanh, and another Tanh.
    Optimized: Channel-wise min + double tanh fused into a single CUDA kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        # x shape: (B, C, H, W)
        # Allocate output tensor for shape (B, 1, H, W)
        y = torch.empty((x.size(0), 1, x.size(2), x.size(3)), device=x.device, dtype=x.dtype)
        
        # Execute fused CUDA kernel
        fused_ext.fused_min_tanh_cuda(x, y)
        return y
