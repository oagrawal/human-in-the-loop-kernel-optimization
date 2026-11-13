import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <cuda_runtime.h>

__global__ void compute_mean_var_kernel(const float* x, float* mean, float* var, int N, int C, int D, int H, int W, int G) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int channels_per_group = C / G;
    int spatial_size = D * H * W;
    int group_size = channels_per_group * spatial_size;

    int tid = threadIdx.x;
    extern __shared__ float sdata[];

    float sum = 0.0f;
    float sum_sq = 0.0f;
    int start = n * C * spatial_size + g * channels_per_group * spatial_size;

    for (int i = tid; i < group_size; i += blockDim.x) {
        float val = x[start + i];
        sum += val;
        sum_sq += val * val;
    }
    sdata[tid] = sum;
    sdata[tid + blockDim.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
            sdata[tid + blockDim.x] += sdata[tid + stride + blockDim.x];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float count = (float)group_size;
        mean[n * G + g] = sdata[0] / count;
        var[n * G + g] = sdata[blockDim.x] / count - mean[n * G + g] * mean[n * G + g];
    }
}

__global__ void fuse_relu_groupnorm_kernel(const float* x, const float* mean, const float* var,
                                           const float* weight, const float* bias,
                                           float* out, int N, int C, int D, int H, int W, int G) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * D * H * W;
    if (idx >= total) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int d = (idx / (W * H)) % D;
    int c = (idx / (W * H * D)) % C;
    int n = idx / (W * H * D * C);

    int channels_per_group = C / G;
    int g = c / channels_per_group;

    float val = x[idx];
    val = max(0.0f, val);

    float m = mean[n * G + g];
    float v = var[n * G + g];
    float inv_std = rsqrtf(v + 1e-5f);
    float normed = (val - m) * inv_std;

    out[idx] = normed * weight[c] + bias[c];
}

torch::Tensor fuse_relu_groupnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int groups) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    auto out = torch::zeros_like(x);

    auto mean = torch::empty({N, groups}, torch::dtype(torch::kFloat32)).to(torch::kCUDA);
    auto var = torch::empty({N, groups}, torch::dtype(torch::kFloat32)).to(torch::kCUDA);

    int block_size = 256;
    dim3 grid_mean(N, groups, 1);
    compute_mean_var_kernel<<<grid_mean, block_size, block_size * 2 * sizeof(float)>>>(x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(), N, C, D, H, W, groups);

    int num_blocks = (N * C * D * H * W + block_size - 1) / block_size;
    fuse_relu_groupnorm_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(),
                                                           weight.data_ptr<float>(), bias.data_ptr<float>(),
                                                           out.data_ptr<float>(), N, C, D, H, W, groups);

    return out;
}
"""

cpp_source = "torch::Tensor fuse_relu_groupnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int groups);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fuse_relu_groupnorm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fuse_relu_groupnorm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)