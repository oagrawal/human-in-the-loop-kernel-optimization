import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_linear_relu_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_linear_relu_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int batch_size,
    int in_features,
    int out_features,
    float subtract_value,
    float multiply_value
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int b = idx / out_features;
        int o = idx % out_features;

        float sum = 0.0f;
        // Simple matmul: x[b] @ weight[o]
        // weight is stored as (out_features, in_features)
        // x is (batch_size, in_features)
        // out[b, o] = sum(x[b, i] * weight[o, i]) for i in 0..in_features
        for (int i = 0; i < in_features; ++i) {
            sum += x[b * in_features + i] * weight[o * in_features + i];
        }

        // Add bias
        sum += bias[o];

        // Subtract value
        sum -= subtract_value;

        // Multiply value
        sum *= multiply_value;

        // ReLU
        if (sum < 0.0f) {
            sum = 0.0f;
        }

        out[idx] = sum;
    }
}

torch::Tensor fused_linear_relu_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    float multiply_value
) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = weight.size(0);

    auto out = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * out_features;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_linear_relu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        subtract_value,
        multiply_value
    );

    return out;
}
"""

fused_linear_relu_cpp_source = (
    "torch::Tensor fused_linear_relu_cuda("
    "torch::Tensor x,"
    "torch::Tensor weight,"
    "torch::Tensor bias,"
    "float subtract_value,"
    "float multiply_value"
    ");"
)

fused_linear_relu = load_inline(
    name="fused_linear_relu",
    cpp_sources=fused_linear_relu_cpp_source,
    cuda_sources=fused_linear_relu_source,
    functions=["fused_linear_relu_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value
        self.fused_op = fused_linear_relu

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        return self.fused_op.fused_linear_relu_cuda(
            x,
            weight,
            bias,
            self.subtract_value,
            self.multiply_value
        )