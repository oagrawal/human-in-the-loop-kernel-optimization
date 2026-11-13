import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

custom_cuda_code = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void conv1x1_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    
    if (idx < total_elements) {
        int w = idx % width;
        int h = (idx / width) % height;
        int c_out = (idx / (width * height)) % out_channels;
        int n = idx / (width * height * out_channels);
        
        float sum = 0.0f;
        for (int c_in = 0; c_in < in_channels; ++c_in) {
            sum += weight[c_out * in_channels + c_in] * input[n * in_channels * height * width + c_in * height * width + h * width + w];
        }
        if (bias) sum += bias[c_out];
        
        output[idx] = fmaxf(0.0f, sum);
    }
}

__global__ void conv3x3_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    
    if (idx < total_elements) {
        int w = idx % width;
        int h = (idx / width) % height;
        int c_out = (idx / (width * height)) % out_channels;
        int n = idx / (width * height * out_channels);
        
        float sum = 0.0f;
        for (int c_in = 0; c_in < in_channels; ++c_in) {
            for (int kh = -1; kh <= 1; ++kh) {
                for (int kw = -1; kw <= 1; ++kw) {
                    int in_h = h + kh;
                    int in_w = w + kw;
                    if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                        sum += weight[c_out * in_channels * 9 + c_in * 9 + (kh+1)*3 + (kw+1)] * 
                               input[n * in_channels * height * width + c_in * height * width + in_h * width + in_w];
                    }
                }
            }
        }
        if (bias) sum += bias[c_out];
        
        output[idx] = fmaxf(0.0f, sum);
    }
}

torch::Tensor conv1x1_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto out_channels = weight.size(0);
    
    auto output = torch::zeros({batch_size, out_channels, height, width}, input.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv1x1_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels, height, width
    );
    
    return output;
}

torch::Tensor conv3x3_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto out_channels = weight.size(0);
    
    auto output = torch::zeros({batch_size, out_channels, height, width}, input.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv3x3_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels, height, width
    );
    
    return output;
}
"""

custom_cpp_code = """
torch::Tensor conv1x1_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor conv3x3_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=custom_cpp_code,
    cuda_sources=custom_cuda_code,
    functions=["conv1x1_relu_cuda", "conv3x3_relu_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        super().__init__()
        self.in_channels = in_channels
        self.squeeze_channels = squeeze_channels
        self.expand1x1_channels = expand1x1_channels
        self.expand3x3_channels = expand3x3_channels
        
        self.squeeze_weight = nn.Parameter(torch.randn(squeeze_channels, in_channels, 1, 1))
        self.squeeze_bias = nn.Parameter(torch.zeros(squeeze_channels))
        
        self.expand1x1_weight = nn.Parameter(torch.randn(expand1x1_channels, squeeze_channels, 1, 1))
        self.expand1x1_bias = nn.Parameter(torch.zeros(expand1x1_channels))
        
        self.expand3x3_weight = nn.Parameter(torch.randn(expand3x3_channels, squeeze_channels, 3, 3))
        self.expand3x3_bias = nn.Parameter(torch.zeros(expand3x3_channels))

    def forward(self, x):
        x = custom_ops.conv1x1_relu_cuda(x, self.squeeze_weight, self.squeeze_bias)
        x1 = custom_ops.conv1x1_relu_cuda(x, self.expand1x1_weight, self.expand1x1_bias)
        x2 = custom_ops.conv3x3_relu_cuda(x, self.expand3x3_weight, self.expand3x3_bias)
        return torch.cat([x1, x2], 1)