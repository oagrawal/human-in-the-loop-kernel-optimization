import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void fused_norm_act_kernel(
    const float* x,
    const float* gn_weight,
    const float* gn_bias,
    const float* mul_weight,
    float* out,
    int B, int C, int num_groups, float eps)
{
    int group_idx = blockIdx.x;
    int sample_idx = group_idx / num_groups;
    int group_local_idx = group_idx % num_groups;

    if (sample_idx >= B) return;

    int group_size = C / num_groups;
    int tid = threadIdx.x;

    int base_idx = sample_idx * C + group_local_idx * group_size;

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    // Load and accumulate sums for the group
    for (int i = tid; i < group_size; i += blockDim.x) {
        float val = x[base_idx + i];
        local_sum += val;
        local_sum_sq += val * val;
    }

    // Warp-level reduction for sum and sum_sq
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        local_sum_sq += __shfl_down_sync(0xFFFFFFFF, local_sum_sq, offset);
    }

    float mean = 0.0f;
    float var = 0.0f;
    float std = 1.0f;
    if (tid == 0) {
        mean = local_sum / group_size;
        var = local_sum_sq / group_size - mean * mean;
        std = sqrtf(fmaxf(var, 0.0f) + eps);
    }

    // Broadcast mean and std to all threads in the warp
    mean = __shfl_sync(0xFFFFFFFF, mean, 0);
    std = __shfl_sync(0xFFFFFFFF, std, 0);

    // Normalize and apply fused activations
    for (int i = tid; i < group_size; i += blockDim.x) {
        float val = x[base_idx + i];
        float x_hat = (val - mean) / std;

        int idx = group_local_idx * group_size + i;
        float gn_out = gn_weight[idx] * x_hat + gn_bias[idx];

        float swish1 = gn_out * sigmoid(gn_out);
        float mul_out = swish1 * mul_weight[idx];
        float out_val = mul_out * sigmoid(mul_out);

        out[base_idx + i] = out_val;
    }
}

torch::Tensor fused_norm_act_cuda(torch::Tensor x, torch::Tensor gn_weight, torch::Tensor gn_bias, torch::Tensor mul_weight, int num_groups, float eps) {
    int B = x.size(0);
    int C = x.size(1);
    auto out = torch::empty_like(x);

    int num_blocks = B * num_groups;
    int block_size = 32;

    fused_norm_act_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        mul_weight.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, num_groups, eps
    );
    return out;
}
"""

fused_cpp = "torch::Tensor fused_norm_act_cuda(torch::Tensor x, torch::Tensor gn_weight, torch::Tensor gn_bias, torch::Tensor mul_weight, int num_groups, float eps);"

fused_module = load_inline(
    name="fused_norm_act",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_norm_act_cuda"],
    verbose=False,
    extra_cflags=["-O3", "-std=c++14"],
    extra_ldflags=[""],
    with_cuda=True
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))
        self.num_groups = num_groups
        self.eps = 1e-5

    def forward(self, x):
        x = self.gemm(x)
        gn_weight = self.group_norm.weight.contiguous()
        gn_bias = self.group_norm.bias.contiguous()
        mul_weight = self.multiply_weight.contiguous()
        x = fused_module.fused_norm_act_cuda(x, gn_weight, gn_bias, mul_weight, self.num_groups, self.eps)
        return x