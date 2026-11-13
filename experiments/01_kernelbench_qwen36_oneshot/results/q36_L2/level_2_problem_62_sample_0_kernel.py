import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_gn_leaky_relu_add_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gn_weight,
    const float* __restrict__ gn_bias,
    float* __restrict__ out,
    int batch_size,
    int channels,
    int num_groups,
    float eps,
    float negative_slope)
{
    int b = blockIdx.x;
    int g = blockIdx.y;
    int group_channels = channels / num_groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < group_channels; ++i) {
        int c = g * group_channels + i;
        int idx = b * channels + c;
        float val = x[idx];
        sum += val;
        sum_sq += val * val;
    }

    for (int offset = 8; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, offset);
    }

    __shared__ float s_mean_var[2];
    if (threadIdx.x == 0) {
        float mean = sum / group_channels;
        float var = sum_sq / group_channels - mean * mean + eps;
        float inv_std = rsqrtf(var);
        s_mean_var[0] = mean;
        s_mean_var[1] = inv_std;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < group_channels; i += blockDim.x) {
        int c = g * group_channels + i;
        int idx = b * channels + c;
        float val = x[idx];
        float normalized = (val - s_mean_var[0]) * s_mean_var[1];
        float scaled = normalized * gn_weight[c] + gn_bias[c];
        float activated = (scaled > 0.0f) ? scaled : scaled * negative_slope;
        out[idx] = activated + activated;
    }
}

torch::Tensor fused_gn_leaky_relu_add_cuda(
    torch::Tensor x,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int num_groups,
    float eps,
    float negative_slope)
{
    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto out = torch::empty_like(x);

    dim3 block(32);
    dim3 grid(batch_size, num_groups);

    fused_gn_leaky_relu_add_kernel<<<grid, block>>>(
        x.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size, channels, num_groups, eps, negative_slope
    );

    return out;
}
"""

cpp_source = "torch::Tensor fused_gn_leaky_relu_add_cuda(torch::Tensor x, torch::Tensor gn_weight, torch::Tensor gn_bias, int num_groups, float eps, float negative_slope);"

fused_gn_leaky_relu_add = load_inline(
    name="fused_gn_leaky_relu_add",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_gn_leaky_relu_add_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.num_groups = num_groups
        self.eps = eps
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.fc(x)
        x = fused_gn_leaky_relu_add.fused_gn_leaky_relu_add_cuda(
            x, self.gn.weight, self.gn.bias, self.num_groups, self.eps, self.negative_slope
        )
        return x