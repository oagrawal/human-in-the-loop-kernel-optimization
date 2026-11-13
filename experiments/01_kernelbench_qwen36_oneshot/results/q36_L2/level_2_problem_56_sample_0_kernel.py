import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_linear_sigmoid_sum_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int input_size,
    int hidden_size) {
    int b = blockIdx.x;
    if (b >= batch_size) return;

    float sum = 0.0f;
    const float* x_row = x + b * input_size;

    for (int j = 0; j < hidden_size; ++j) {
        float val = 0.0f;
        const float* w_row = weight + j * input_size;
        for (int k = 0; k < input_size; ++k) {
            val += w_row[k] * x_row[k];
        }
        val += bias[j];
        float sig = 1.0f / (1.0f + expf(-val));
        sum += sig;
    }
    output[b] = sum;
}

torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto input_size = x.size(1);
    auto hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, 1}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    fused_linear_sigmoid_sum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );

    return output;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_linear_sigmoid_sum_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return fused_ops.fused_linear_sigmoid_sum_cuda(
            x, self.linear.weight, self.linear.bias
        )