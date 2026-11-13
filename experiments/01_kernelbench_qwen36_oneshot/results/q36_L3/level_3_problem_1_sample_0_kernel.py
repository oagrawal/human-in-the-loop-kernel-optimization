import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.cpp_extension import load_inline

matmul_relu_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void matmul_relu_kernel(const float* x, const float* w, const float* b, float* out, int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx < total) {
        int batch_idx = idx / out_features;
        int out_idx = idx % out_features;

        float sum = 0.0f;
        const float* x_row = x + batch_idx * in_features;
        const float* w_col = w + out_idx * in_features;
        for (int k = 0; k < in_features; ++k) {
            sum += x_row[k] * w_col[k];
        }
        sum += b[out_idx];
        out[idx] = fmaxf(0.0f, sum);
    }
}

torch::Tensor matmul_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = w.size(0);

    auto out = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int grid_size = (batch_size * out_features + block_size - 1) / block_size;

    matmul_relu_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), batch_size, in_features, out_features);

    return out;
}
"""

matmul_relu_cpp_source = "torch::Tensor matmul_relu_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"

matmul_relu = load_inline(
    name="matmul_relu",
    cpp_sources=matmul_relu_cpp_source,
    cuda_sources=matmul_relu_cuda_source,
    functions=["matmul_relu_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O3"]
)

class ModelNew(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super(ModelNew, self).__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        current_size = input_size
        for layer_size in layer_sizes:
            w = torch.empty(layer_size, current_size)
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(torch.zeros(layer_size)))
            current_size = layer_size

        w = torch.empty(output_size, current_size)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weights.append(nn.Parameter(w))
        self.biases.append(nn.Parameter(torch.zeros(output_size)))

    def forward(self, x):
        for i in range(len(self.weights)):
            x = matmul_relu.matmul_relu_cuda(x, self.weights[i], self.biases[i])
        return x