import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

post_conv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void post_conv_kernel(const float* input, const float* bias, float* output, 
                                 int batch_size, int channels, int height, int width, 
                                 float scaling_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * height * width;
    if (idx >= total_elements) return;

    int c = idx / (height * width);

    float val = tanhf(input[idx]);
    val *= scaling_factor;
    val += bias[c];
    output[idx] = val;
}

torch::Tensor post_conv_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    int total_elements = batch_size * channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    post_conv_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        output.data_ptr<float>(), 
        batch_size, channels, height, width, 
        scaling_factor
    );

    return output;
}
"""

post_conv_cpp_source = (
    "torch::Tensor post_conv_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);"
)

post_conv = load_inline(
    name="post_conv",
    cpp_sources=post_conv_cpp_source,
    cuda_sources=post_conv_source,
    functions=["post_conv_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = post_conv.post_conv_cuda(x, self.bias.contiguous(), self.scaling_factor)
        x = self.max_pool(x)
        return x