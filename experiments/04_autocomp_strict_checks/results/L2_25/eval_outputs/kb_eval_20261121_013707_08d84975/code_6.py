import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_channel_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int B, int C, int H, int W) {
    
    // Map grid dimensions to batch and height, thread to width
    int b = blockIdx.x;
    int h = blockIdx.y;
    int w = threadIdx.x;
    
    if (b >= B || h >= H || w >= W) return;
    
    // Calculate base offset for the (b, h, w) coordinate at channel 0
    // Input layout is [B, C, H, W] with strides [C*H*W, H*W, W, 1]
    int base_offset = b * C * H * W + h * W + w;
    int stride_c = H * W;
    
    // Initialize min_val with the value at channel 0
    float min_val = input[base_offset];
    
    // Iterate over remaining channels to find the minimum
    for (int c = 1; c < C; ++c) {
        float val = input[base_offset + c * stride_c];
        if (val < min_val) {
            min_val = val;
        }
    }
    
    // Write result to output tensor [B, 1, H, W]
    // Output layout is [B, 1, H, W] with strides [H*W, H*W, W, 1]
    // Output index for (b, 0, h, w) is b*H*W + h*W + w
    output[b * H * W + h * W + w] = min_val;
}

torch::Tensor min_channel_cuda(torch::Tensor input) {
    auto B = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    
    // Create output tensor with shape [B, 1, H, W]
    auto output = torch::empty({B, 1, H, W}, input.options());
    
    // Configure kernel launch parameters
    // Block size covers width dimension
    dim3 block(256);
    // Grid covers batch and height dimensions
    dim3 grid(B, H);
    
    // Launch kernel
    min_channel_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W);
        
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("min_channel_cuda", &min_channel_cuda, "Minimum reduction along channel dimension (CUDA)");
}
"""

class ModelNew(nn.Module):
    """
    ModelNew that performs a convolution, applies a custom CUDA minimum operation, Tanh, and another Tanh.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        
        # Load the custom CUDA kernel using load_inline
        self.min_fn = torch.utils.cpp_extension.load_inline(
            name='min_channel_kernel',
            cpp_sources='',
            cuda_sources=cuda_source,
            functions=['min_channel_cuda'],
            is_python_module=False,
            verbose=False
        ).min_channel_cuda

    def forward(self, x):
        x = self.conv(x)
        x = self.min_fn(x)  # Apply custom CUDA minimum operation along the channel dimension
        x = torch.tanh(x)
        x = torch.tanh(x)
        return x

batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
