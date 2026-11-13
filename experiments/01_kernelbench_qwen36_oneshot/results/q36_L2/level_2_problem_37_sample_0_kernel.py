import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <algorithm>

__global__ void fused_linear_swish_bias_kernel(
    const float* x,
    const float* weight,
    const float* bias_lin,
    const float* bias_custom,
    float* out,
    int batch_size,
    int in_features,
    int out_features)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = batch_size * out_features;

    for (int i = idx; i < total; i += stride) {
        int sample = i / out_features;
        int feat = i % out_features;

        float acc = 0.0f;
        const float* x_ptr = x + sample * in_features;
        const float* w_ptr = weight + feat * in_features;

        for (int k = 0; k < in_features; ++k) {
            acc += x_ptr[k] * w_ptr[k];
        }

        acc += bias_lin[feat];

        float s = 1.0f / (1.0f + expf(-acc));
        out[i] = acc * s + bias_custom[feat];
    }
}

torch::Tensor fused_linear_swish_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias_lin, torch::Tensor bias_custom) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = weight.size(0);

    auto out = torch::empty({batch_size, out_features}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * out_features;
    int num_blocks = std::min(65535, (total_elements + block_size - 1) / block_size);
    if (num_blocks < 1) num_blocks = 1;

    fused_linear_swish_bias_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_lin.data_ptr<float>(),
        bias_custom.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, in_features, out_features
    );

    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_linear_swish_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias_lin, torch::Tensor bias_custom);"

fused_op = load_inline(
    name="fused_linear_swish_bias",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_linear_swish_bias_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias_linear = nn.Parameter(torch.randn(out_features))
        self.bias_custom = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = fused_op.fused_linear_swish_bias_cuda(x, self.weight, self.bias_linear, self.bias_custom)
        x = self.group_norm(x)
        return x