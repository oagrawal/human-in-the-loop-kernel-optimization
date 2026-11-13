import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

custom_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <math.h>

__global__ void linear1_kernel(const float* x, const float* weight, const float* bias, float* out, int batch, int input_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden_size;
    if (idx < total) {
        int i = idx / hidden_size;
        int j = idx % hidden_size;
        float sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            sum += x[i * input_size + k] * weight[j * input_size + k];
        }
        out[idx] = sum + bias[j];
    }
}

__global__ void sigmoid_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = 1.0f / (1.0f + expf(-val));
    }
}

__global__ void linear2_logsumexp_kernel(const float* x, const float* weight, const float* bias, float* out, int batch, int hidden_size, int output_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < batch) {
        float max_val = -1e30f;
        float sum_exp = 0.0f;
        for (int j = 0; j < output_size; ++j) {
            float val = 0.0f;
            for (int k = 0; k < hidden_size; ++k) {
                val += x[i * hidden_size + k] * weight[j * hidden_size + k];
            }
            val += bias[j];
            if (val > max_val) {
                sum_exp = sum_exp * expf(max_val - val) + 1.0f;
                max_val = val;
            } else {
                sum_exp += expf(val - max_val);
            }
        }
        out[i] = logf(sum_exp) + max_val;
    }
}

torch::Tensor linear1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int batch = x.size(0);
    int input_size = x.size(1);
    int hidden_size = weight.size(0);
    auto out = torch::empty({batch, hidden_size}, x.options());
    const int block_size = 256;
    int num_blocks = (batch * hidden_size + block_size - 1) / block_size;
    linear1_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), batch, input_size, hidden_size);
    return out;
}

torch::Tensor sigmoid_cuda(torch::Tensor x) {
    int size = x.numel();
    auto out = torch::empty_like(x);
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    sigmoid_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor linear2_logsumexp_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int batch = x.size(0);
    int hidden_size = x.size(1);
    int output_size = weight.size(0);
    auto out = torch::empty({batch}, x.options());
    const int block_size = 256;
    int num_blocks = (batch + block_size - 1) / block_size;
    linear2_logsumexp_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), batch, hidden_size, output_size);
    return out;
}
"""

custom_ops_cpp = """
torch::Tensor linear1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor sigmoid_cuda(torch::Tensor x);
torch::Tensor linear2_logsumexp_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=custom_ops_cpp,
    cuda_sources=custom_ops_source,
    functions=["linear1_cuda", "sigmoid_cuda", "linear2_logsumexp_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = custom_ops.linear1_cuda(x, self.linear1.weight, self.linear1.bias)
        x = custom_ops.sigmoid_cuda(x)
        x = custom_ops.linear2_logsumexp_cuda(x, self.linear2.weight, self.linear2.bias)
        return x