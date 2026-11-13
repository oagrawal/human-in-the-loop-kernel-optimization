import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void compute_mean_var_kernel(const float* x, float* mean, float* var, int N, int C, int H, int W) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    if (n >= N || c >= C) return;

    int total = H * W;
    int base_idx = n * C * H * W + c * H * W;

    __shared__ float s_sum[512];
    __shared__ float s_sum_sq[512];
    unsigned int tid = threadIdx.x;
    
    float sum = 0.0f;
    float sum_sq = 0.0f;
    
    for (int i = tid; i < total; i += blockDim.x) {
        float val = x[base_idx + i];
        sum += val;
        sum_sq += val * val;
    }
    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float m = s_sum[0] / total;
        float v = s_sum_sq[0] / total - m * m;
        v = fmaxf(v, 0.0f);
        mean[n * C + c] = m;
        var[n * C + c] = v;
    }
}

__global__ void instance_norm_kernel(const float* x, const float* mean, const float* var, 
                                     const float* weight, const float* bias, float* out, 
                                     int N, int C, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H * W;
    if (idx >= total) return;

    int n = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);

    float m = mean[n * C + c];
    float v = var[n * C + c];
    float inv_std = rsqrtf(v + eps);

    float val = x[idx];
    float normed = (val - m) * inv_std;
    float out_val = normed * weight[c] + bias[c];

    out[idx] = out_val;
}

torch::Tensor instance_norm2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps) {
    if (!x.is_contiguous()) {
        throw std::runtime_error("Input tensor must be contiguous");
    }
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto mean = torch::empty({N, C}, x.options());
    auto var = torch::empty({N, C}, x.options());
    auto out = torch::empty_like(x);

    const int block_size = 512;
    dim3 grid_mean(N, C);
    dim3 grid_norm((N * C * H * W + block_size - 1) / block_size);

    compute_mean_var_kernel<<<grid_mean, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(), N, C, H, W);
    instance_norm_kernel<<<grid_norm, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(), 
                                                     weight.data_ptr<float>(), bias.data_ptr<float>(), 
                                                     out.data_ptr<float>(), N, C, H, W, eps);

    return out;
}
"""

cpp_source = "torch::Tensor instance_norm2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps);"

instance_norm_cuda = load_inline(
    name="instance_norm_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["instance_norm2d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm_cuda.instance_norm2d_cuda(x, self.weight, self.bias, self.eps)