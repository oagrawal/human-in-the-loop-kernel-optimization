import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* input, float* output, float add_val, float mul_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx] + add_val;
        if (val > 0.0f) val = 0.0f;
        float x = val;
        float coef = 0.044715f;
        float sqrt_2_pi = 0.79788456080f;
        float tanh_arg = sqrt_2_pi * (x + coef * x * x * x);
        float tanh_out = tanhf(tanh_arg);
        float gelu_out = 0.5f * x * (1.0f + tanh_out);
        output[idx] = gelu_out * mul_val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float add_value, float multiply_value) {
    auto size = input.numel();
    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    fused_ops_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), add_value, multiply_value, size);
    return output;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_ops_cuda(torch::Tensor input, float add_value, float multiply_value);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["fused_ops_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.add_value, self.multiply_value)
        return x