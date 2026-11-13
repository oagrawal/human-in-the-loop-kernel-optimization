import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for GEMM, scaling, and LeakyReLU
fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_gemm_scale_leakyrelu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_features,
    int out_features,
    float multiplier,
    float neg_slope)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx >= total) return;

    int batch_idx = idx / out_features;
    int out_idx = idx % out_features;

    float sum = 0.0f;
    const float* x_ptr = x + batch_idx * in_features;
    const float* w_ptr = weight + out_idx * in_features;

    for (int k = 0; k < in_features; ++k) {
        sum += x_ptr[k] * w_ptr[k];
    }

    if (bias != nullptr) {
        sum += bias[out_idx];
    }

    sum *= multiplier;
    out[idx] = sum > 0.0f ? sum : sum * neg_slope;
}

torch::Tensor fused_gemm_scale_leakyrelu(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    float neg_slope)
{
    auto batch_size = x.size(0);
    auto in_features = x.size(1);
    auto out_features = weight.size(0);

    auto out = torch::empty({batch_size, out_features}, x.options());

    int block_size = 256;
    int grid_size = (batch_size * out_features + block_size - 1) / block_size;

    fused_gemm_scale_leakyrelu_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        multiplier,
        neg_slope
    );

    return out;
}
"""

fused_cpp = "torch::Tensor fused_gemm_scale_leakyrelu(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float multiplier, float neg_slope);"

# Compile the inline CUDA code
fused_module = load_inline(
    name="fused_module",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_gemm_scale_leakyrelu"],
    verbose=True,
    extra_cflags=["-O3", "-std=c++14"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=True)
        self.multiplier = multiplier
        self.negative_slope = negative_slope
        self.fused_op = fused_module.fused_gemm_scale_leakyrelu

    def forward(self, x):
        weight = self.gemm.weight
        bias = self.gemm.bias
        return self.fused_op(x, weight, bias, self.multiplier, self.negative_slope)

def get_inputs():
    batch_size = 1024
    in_features = 8192
    return [torch.rand(batch_size, in_features).cuda()]

def get_init_inputs():
    in_features = 8192
    out_features = 8192
    multiplier = 2.0
    negative_slope = 0.1
    return [in_features, out_features, multiplier, negative_slope]