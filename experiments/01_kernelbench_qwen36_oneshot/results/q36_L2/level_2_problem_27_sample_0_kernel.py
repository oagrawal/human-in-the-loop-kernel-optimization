import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void compute_group_stats_kernel(const float* __restrict__ x, float* __restrict__ means, float* __restrict__ inv_stds, int B, int C, int S, int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_groups = B * G;
    if (idx >= total_groups) return;

    int b = idx / G;
    int g = idx % G;
    int Cg = C / G;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    int count = Cg * S;

    const float* x_ptr = x + b * C * S + g * Cg * S;

    for (int i = 0; i < count; i++) {
        float val = x_ptr[i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / count;
    float var = sum_sq / count - mean * mean;
    float std = sqrtf(var + eps);
    float inv_std = 1.0f / std;

    means[idx] = mean;
    inv_stds[idx] = inv_std;
}

__global__ void apply_hardswish_groupnorm_mean_kernel(const float* __restrict__ x, const float* __restrict__ means, const float* __restrict__ inv_stds, float* __restrict__ out, const float* __restrict__ gamma, const float* __restrict__ beta, int B, int C, int S, int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C;
    if (idx >= total_elements) return;

    int b = idx / C;
    int c = idx % C;
    int g = c / (C / G);

    int stat_idx = b * G + g;
    float mean = means[stat_idx];
    float inv_std = inv_stds[stat_idx];

    float sum = 0.0f;
    const float* x_ptr = x + b * C * S + c * S;

    for (int i = 0; i < S; i++) {
        float val = x_ptr[i];
        // HardSwish: x * relu6(x + 3) / 6
        val = val * fmaxf(0.0f, fminf(6.0f, val + 3.0f)) / 6.0f;
        // Normalize
        val = (val - mean) * inv_std;
        // Accumulate for mean pooling
        sum += val;
    }

    float pooled = sum / S;
    out[idx] = gamma[c] * pooled + beta[c];
}

torch::Tensor fused_ops_forward(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int B, int C, int S, int G, float eps) {
    auto means = torch::zeros({B * G}, x.options());
    auto inv_stds = torch::zeros({B * G}, x.options());

    int total_groups = B * G;
    int block_size = 256;
    int num_blocks = (total_groups + block_size - 1) / block_size;

    compute_group_stats_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), means.data_ptr<float>(), inv_stds.data_ptr<float>(), B, C, S, G, eps);

    auto out = torch::zeros({B, C}, x.options());
    int total_elements = B * C;
    num_blocks = (total_elements + block_size - 1) / block_size;

    apply_hardswish_groupnorm_mean_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), means.data_ptr<float>(), inv_stds.data_ptr<float>(), out.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), B, C, S, G, eps);

    return out;
}
"""

cpp_source = """
torch::Tensor fused_ops_forward(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int B, int C, int S, int G, float eps);
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_ops_forward"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.num_groups = num_groups
        self.eps = 1e-5
        self.gamma = nn.Parameter(torch.ones(out_channels))
        self.beta = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        x = self.conv(x)
        B, C, D, H, W = x.shape
        S = D * H * W
        G = self.num_groups
        return fused_ops.fused_ops_forward(x, self.gamma, self.beta, B, C, S, G, self.eps)