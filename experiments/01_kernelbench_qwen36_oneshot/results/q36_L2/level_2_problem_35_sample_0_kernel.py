import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA source code for custom operators
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// HardSwish: x * (x + 3) / 6 for x in [0, 6], 0 if x < 0, 6 if x > 6
// Equivalent to x * min(max(x + 3, 0), 6) / 6
__device__ float hardswish(float x) {
    return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

// Mish: x * tanh(log(1 + exp(x)))
__device__ float mish(float x) {
    return x * tanhf(logf(1.0f + expf(x)));
}

__global__ void conv_sub_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_value,
    float* output,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int out_channels,
    int kernel_size,
    int out_height,
    int out_width) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * out_height * out_width;
    
    if (idx >= total_elements) return;
    
    // Decompose linear index to (n, c, h, w)
    int w = idx % out_width;
    int h = (idx / out_width) % out_height;
    int c = (idx / (out_height * out_width)) % out_channels;
    int n = idx / (out_height * out_width * out_channels);
    
    int h_in = h; // stride is 1
    int w_in = w;
    
    float sum = 0.0f;
    
    // Compute convolution sum
    for (int i = 0; i < in_channels; ++i) {
        for (int y = 0; y < kernel_size; ++y) {
            for (int x = 0; x < kernel_size; ++x) {
                int h_idx = h_in + y;
                int w_idx = w_in + x;
                
                // Input index: (N, C, H, W)
                int input_idx = (n * in_channels + i) * height * width + h_idx * width + w_idx;
                
                // Weight index: (C_out, C_in, K, K)
                int weight_idx = (c * in_channels + i) * kernel_size * kernel_size + y * kernel_size + x;
                
                sum += weight[weight_idx] * input[input_idx];
            }
        }
    }
    
    // Add bias and subtract value
    // bias is per output channel
    sum += bias[c] - subtract_value;
    
    // Apply HardSwish activation
    output[idx] = hardswish(sum);
}

__global__ void maxpool_mish_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int height,
    int width,
    int pool_kernel_size,
    int out_height,
    int out_width) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * out_height * out_width;
    
    if (idx >= total_elements) return;
    
    // Decompose linear index to (n, c, h, w)
    int w = idx % out_width;
    int h = (idx / out_width) % out_height;
    int c = (idx / (out_height * out_width)) % channels;
    int n = idx / (out_height * out_width * channels);
    
    // MaxPool2d with stride = kernel_size
    int h_in = h * pool_kernel_size;
    int w_in = w * pool_kernel_size;
    
    float max_val = -FLT_MAX;
    
    // Find max in the pooling window
    for (int y = 0; y < pool_kernel_size; ++y) {
        for (int x = 0; x < pool_kernel_size; ++x) {
            int h_idx = h_in + y;
            int w_idx = w_in + x;
            
            int input_idx = (n * channels + c) * height * width + h_idx * width + w_idx;
            
            if (input[input_idx] > max_val) {
                max_val = input[input_idx];
            }
        }
    }
    
    // Apply Mish activation
    output[idx] = mish(max_val);
}

torch::Tensor conv_sub_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value) {
    
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto out_channels = weight.size(0);
    auto kernel_size = weight.size(2);
    
    auto out_height = height - kernel_size + 1;
    auto out_width = width - kernel_size + 1;
    
    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());
    
    int block_size = 256;
    int total_elements = batch_size * out_channels * out_height * out_width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv_sub_hardswish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_value,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        out_channels,
        kernel_size,
        out_height,
        out_width
    );
    
    return output;
}

torch::Tensor maxpool_mish_cuda(
    torch::Tensor input,
    int pool_kernel_size) {
    
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    
    auto out_height = height / pool_kernel_size;
    auto out_width = width / pool_kernel_size;
    
    auto output = torch::empty({batch_size, channels, out_height, out_width}, input.options());
    
    int block_size = 256;
    int total_elements = batch_size * channels * out_height * out_width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    maxpool_mish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        pool_kernel_size,
        out_height,
        out_width
    );
    
    return output;
}
"""

cpp_source = """
torch::Tensor conv_sub_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value);
torch::Tensor maxpool_mish_cuda(torch::Tensor input, int pool_kernel_size);
"""

# Compile the inline CUDA code
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_sub_hardswish_cuda", "maxpool_mish_cuda"],
    verbose=False,
    extra_cflags=["-std=c++14", "-O2"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        # Fuse Conv2d, subtraction, and HardSwish
        x = custom_ops.conv_sub_hardswish_cuda(x, self.conv.weight, self.conv.bias, self.subtract_value)
        # Fuse MaxPool2d and Mish
        x = custom_ops.maxpool_mish_cuda(x, self.pool_kernel_size)
        return x