import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

fused_cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ inline float mish(float x) {
    float softplus = fmaxf(x, 0.0f) + logf(1.0f + expf(-fabsf(x)));
    return x * tanhf(softplus);
}

__global__ void fused_linear_mish_mish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int b = idx / out_features;
        int o = idx % out_features;

        float sum = 0.0f;
        const float* x_row = x + b * in_features;
        const float* w_row = weight + o * in_features;

        #pragma unroll
        for (int i = 0; i < in_features; ++i) {
            sum += x_row[i] * w_row[i];
        }
        sum += bias[o];

        float y = mish(mish(sum));
        out[idx] = y;
    }
}

torch::Tensor fused_linear_mish_mish_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = weight.size(0);

    auto out = torch::zeros({batch_size, out_features}, x.options());

    const int block_size = 256;
    const int num_blocks = (batch_size * out_features + block_size - 1) / block_size;

    fused_linear_mish_mish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_linear_mish_mish_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_module = load_inline(
    name="fused_linear_mish_mish",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_cuda_source,
    functions=["fused_linear_mish_mish_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[]
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return fused_module.fused_linear_mish_mish_cuda(x, self.weight, self.bias)