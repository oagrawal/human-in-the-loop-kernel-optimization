import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_conv_relu_add_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_conv_relu_add_kernel(
    const float* x, const float* weight, const float* bias, float* out,
    int batch_size, int in_channels, int out_channels,
    int in_height, int in_width, int kernel_size,
    int out_height, int out_width) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = batch_size * out_channels * out_height * out_width;
    
    if (idx >= total_threads) return;
    
    int w = idx % out_width;
    int h = (idx / out_width) % out_height;
    int c_out = (idx / (out_width * out_height)) % out_channels;
    int b = idx / (out_width * out_height * out_channels);
    
    float sum = 0.0f;
    for (int k_h = 0; k_h < kernel_size; ++k_h) {
        for (int k_w = 0; k_w < kernel_size; ++k_w) {
            int input_h = h + k_h;
            int input_w = w + k_w;
            
            for (int c_in = 0; c_in < in_channels; ++c_in) {
                int x_idx = ((b * in_channels + c_in) * in_height + input_h) * in_width + input_w;
                int w_idx = ((c_out * in_channels + c_in) * kernel_size + k_h) * kernel_size + k_w;
                sum += x[x_idx] * weight[w_idx];
            }
        }
    }
    
    sum += bias[c_out];
    sum = max(0.0f, sum);
    
    int out_idx = ((b * out_channels + c_out) * out_height + h) * out_width + w;
    out[out_idx] = sum;
}

torch::Tensor fused_conv_relu_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto in_channels = x.size(1);
    auto in_height = x.size(2);
    auto in_width = x.size(3);
    auto out_channels = weight.size(0);
    auto kernel_size = weight.size(2);
    auto out_height = in_height - kernel_size + 1;
    auto out_width = in_width - kernel_size + 1;
    
    auto out = torch::zeros({batch_size, out_channels, out_height, out_width}, x.options());
    
    const int block_size = 256;
    int total_threads = batch_size * out_channels * out_height * out_width;
    int num_blocks = (total_threads + block_size - 1) / block_size;
    
    fused_conv_relu_add_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        in_height, in_width, kernel_size,
        out_height, out_width
    );
    
    return out;
}
"""

fused_conv_relu_add_cpp_source = "torch::Tensor fused_conv_relu_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_conv_relu_add = load_inline(
    name="fused_conv_relu_add",
    cpp_sources=fused_conv_relu_add_cpp_source,
    cuda_sources=fused_conv_relu_add_source,
    functions=["fused_conv_relu_add_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.out_channels = out_channels
        self.fused_op = fused_conv_relu_add

    def forward(self, x):
        weight = self.conv.weight
        bias_flat = self.bias.view(-1)
        return self.fused_op.fused_conv_relu_add_cuda(x, weight, bias_flat)