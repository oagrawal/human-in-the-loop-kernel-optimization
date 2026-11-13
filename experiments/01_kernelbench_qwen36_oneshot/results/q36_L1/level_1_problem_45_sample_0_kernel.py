import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

avg_pool2d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void avg_pool2d_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch_size,
    int channels,
    int height,
    int width,
    int kernel_size,
    int stride,
    int height_out,
    int width_out) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out = batch_size * channels * height_out * width_out;
    float div = 1.0f / (kernel_size * kernel_size);
    
    if (idx < total_out) {
        int w_out = idx % width_out;
        int h_out = (idx / width_out) % height_out;
        int c = (idx / (width_out * height_out)) % channels;
        int n = idx / (width_out * height_out * channels);
        
        float sum = 0.0f;
        int base_idx = ((n * channels + c) * height + h_out * stride) * width + w_out * stride;
        
        for (int ky = 0; ky < kernel_size; ++ky) {
            int row_idx = base_idx + ky * width;
            for (int kx = 0; kx < kernel_size; ++kx) {
                sum += x[row_idx + kx];
            }
        }
        
        out[idx] = sum * div;
    }
}

torch::Tensor avg_pool2d_cuda(torch::Tensor x, int kernel_size, int stride, int padding) {
    TORCH_CHECK(x.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(x.dim() == 4, "Input must be 4D tensor (N, C, H, W)");
    TORCH_CHECK(padding == 0, "Padding is not supported in this custom kernel");
    
    int batch_size = x.size(0);
    int channels = x.size(1);
    int height = x.size(2);
    int width = x.size(3);
    
    int h_out = (height - kernel_size) / stride + 1;
    int w_out = (width - kernel_size) / stride + 1;
    
    auto out = torch::zeros({batch_size, channels, h_out, w_out}, x.options());
    
    const int block_size = 256;
    int total_out = batch_size * channels * h_out * w_out;
    int num_blocks = (total_out + block_size - 1) / block_size;
    
    avg_pool2d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, channels, height, width,
        kernel_size, stride, h_out, w_out
    );
    
    return out;
}
"""

avg_pool2d_cpp_source = "torch::Tensor avg_pool2d_cuda(torch::Tensor x, int kernel_size, int stride, int padding);"

avg_pool2d = load_inline(
    name="avg_pool2d_cuda",
    cpp_sources=avg_pool2d_cpp_source,
    cuda_sources=avg_pool2d_cuda_source,
    functions=["avg_pool2d_cuda"],
    verbose=True,
    extra_cflags=["-O2"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool2d.avg_pool2d_cuda(x, self.kernel_size, self.stride, self.padding)