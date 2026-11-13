import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void bias_sub_tanh_kernel(const float* input, const float* bias, float* output, int batch_size, int out_channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int spatial_size = height * width;
    int total = batch_size * out_channels * spatial_size;
    if (idx < total) {
        int channel = (idx / spatial_size) % out_channels;
        float val = input[idx] - bias[channel];
        output[idx] = tanhf(val);
    }
}

torch::Tensor bias_sub_tanh_cuda(torch::Tensor input, torch::Tensor bias) {
    auto batch_size = input.size(0);
    auto out_channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);

    auto output = torch::empty_like(input);

    const int block_size = 256;
    int total_elements = batch_size * out_channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    bias_sub_tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), batch_size, out_channels, height, width);

    return output;
}
"""

cpp_source = "torch::Tensor bias_sub_tanh_cuda(torch::Tensor input, torch::Tensor bias);"

custom_ops = load_inline(
    name="bias_sub_tanh",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["bias_sub_tanh_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 

    def forward(self, x):
        x = self.conv_transpose(x)
        x = custom_ops.bias_sub_tanh_cuda(x, self.bias)
        return x