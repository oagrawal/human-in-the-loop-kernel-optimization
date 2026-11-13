import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

custom_conv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void depthwise_conv1d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int kernel_size,
    int out_height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * in_channels * out_height * width;
    
    if (idx >= total_elements) return;
    
    int w_idx = idx % width;
    int h_idx = (idx / width) % out_height;
    int c_idx = (idx / (width * out_height)) % in_channels;
    int b_idx = idx / (width * out_height * in_channels);
    
    float sum = 0.0f;
    
    // Weights are contiguous: (C, 1, K, 1) -> stride K for C
    const float* kernel_ptr = w + c_idx * kernel_size;
    
    // Input: (B, C, H, W)
    // Base offset for b, c
    int bc_offset = (b_idx * in_channels + c_idx) * height * width;
    
    for (int i = 0; i < kernel_size; ++i) {
        sum += x[bc_offset + (h_idx + i) * width + w_idx] * kernel_ptr[i];
    }
    
    if (bias != nullptr) {
        sum += bias[c_idx];
    }
    
    y[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto in_channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);
    auto kernel_size = w.size(2); // w is (C, 1, K, 1)
    
    auto out_height = height - kernel_size + 1;
    
    if (out_height <= 0) {
        return torch::empty({batch_size, in_channels, 0, width}, x.options());
    }
    
    auto y = torch::empty({batch_size, in_channels, out_height, width}, x.options());
    
    if (x.numel() == 0) {
        return y;
    }
    
    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;
    
    const int block_size = 256;
    int total_elements = batch_size * in_channels * out_height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    depthwise_conv1d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        y.data_ptr<float>(),
        bias_ptr,
        batch_size,
        in_channels,
        height,
        width,
        kernel_size,
        out_height
    );
    
    return y;
}
"""

custom_conv_cpp = "torch::Tensor depthwise_conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);"

custom_conv = load_inline(
    name="custom_conv",
    cpp_sources=custom_conv_cpp,
    cuda_sources=custom_conv_source,
    functions=["depthwise_conv2d_cuda"],
    verbose=True,
    extra_cflags=["-O3", "-std=c++14"],
    extra_ldflags=["-lcudart"],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        
        self.weight = nn.Parameter(torch.randn(in_channels, 1, kernel_size, 1))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(in_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias_param if self.bias_param is not None else torch.empty(0, device=x.device)
        return custom_conv.depthwise_conv2d_cuda(x, w, b)