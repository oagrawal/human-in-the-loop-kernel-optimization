import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

linear_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void linear_fused_kernel(const float* __restrict__ out, const float* __restrict__ weight, const float* __restrict__ bias, float* __restrict__ output, int batch_size, int seq_length, int in_features, int out_features) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < batch_size && col < out_features) {
        float sum = 0.0f;
        int last_seq_idx = (seq_length - 1) * in_features;
        #pragma unroll
        for (int k = 0; k < in_features; ++k) {
            sum += out[row * seq_length * in_features + last_seq_idx + k] * weight[col * in_features + k];
        }
        output[row * out_features + col] = sum + bias[col];
    }
}

torch::Tensor linear_fused_cuda(torch::Tensor out, torch::Tensor weight, torch::Tensor bias, int seq_length) {
    int batch_size = out.size(0);
    int in_features = out.size(2);
    int out_features = weight.size(0);

    auto output = torch::zeros({batch_size, out_features}, out.options());

    dim3 block(16, 16);
    dim3 grid((out_features + block.x - 1) / block.x, (batch_size + block.y - 1) / block.y);

    linear_fused_kernel<<<grid, block>>>(out.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), batch_size, seq_length, in_features, out_features);

    return output;
}
"""

linear_cpp_source = "torch::Tensor linear_fused_cuda(torch::Tensor out, torch::Tensor weight, torch::Tensor bias, int seq_length);"

linear_module = load_inline(
    name="linear_fused_module",
    cpp_sources=linear_cpp_source,
    cuda_sources=linear_source,
    functions=["linear_fused_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_ldflags=["-lcudart"]
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(ModelNew, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.linear_op = linear_module

    def forward(self, x, h0, c0):
        out, hn = self.lstm(x, (h0, c0))
        # Fused kernel replaces explicit slicing (out[:, -1, :]) and standard matmul+add_bias
        return self.linear_op.linear_fused_cuda(out, self.fc.weight, self.fc.bias, x.size(1))