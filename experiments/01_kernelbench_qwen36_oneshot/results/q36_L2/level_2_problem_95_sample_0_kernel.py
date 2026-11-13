import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(const float* x, const float* w, const float* b, float* out, int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx >= total) return;

    int b = idx / out_features;
    int o = idx % out_features;

    float sum = 0.0f;
    const float* x_row = x + b * in_features;
    const float* w_row = w + o * in_features;

    for (int i = 0; i < in_features; ++i) {
        sum += x_row[i] * w_row[i];
    }
    sum += b[o];

    // Swish: x * sigmoid(x)
    sum = sum * 0.5f * (1.0f + tanhf(0.5f * sum));

    // Tanh
    sum = tanhf(sum);

    // GELU (approximation)
    float gelu_term = 0.3989423f * (1.0f + tanhf(0.79788456f * (sum + 0.044715f * sum * sum * sum)));
    sum = 0.5f * sum * (1.0f + gelu_term);

    // Hardtanh
    sum = fmaxf(-1.0f, fminf(1.0f, sum));

    out[idx] = sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = w.size(0);
    
    auto out = torch::zeros({batch_size, out_features}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (batch_size * out_features + block_size - 1) / block_size;
    
    fused_ops_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), batch_size, in_features, out_features);
    
    return out;
}
"""

fused_ops_cpp_source = (
    "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
)

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features, bias=False)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.matmul.weight, self.add_value)

batch_size = 1024
in_features = 8192
out_features = 8192
add_value_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, add_value_shape]