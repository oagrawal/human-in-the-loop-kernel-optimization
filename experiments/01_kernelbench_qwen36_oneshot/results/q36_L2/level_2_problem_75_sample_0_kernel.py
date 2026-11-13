import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[col * K + k];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto C = torch::zeros({M, N}, A.options());
    const int block_size = 16;
    dim3 block(block_size, block_size);
    dim3 grid((N + block_size - 1) / block_size, (M + block_size - 1) / block_size);
    gemm_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}

__global__ void groupnorm_kernel(const float* x, float* y, const float* gamma, const float* beta, 
                                 int batch_size, int out_features, int num_groups, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;
    
    int sample_idx = idx / out_features;
    int channel_idx = idx % out_features;
    int group_size = out_features / num_groups;
    int group_start = (channel_idx / group_size) * group_size;
    
    float mean = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        mean += x[sample_idx * out_features + group_start + i];
    }
    mean /= group_size;
    
    float var = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        float val = x[sample_idx * out_features + group_start + i];
        var += (val - mean) * (val - mean);
    }
    var /= group_size;
    
    float inv_std = rsqrtf(var + eps);
    y[idx] = (x[idx] - mean) * inv_std * gamma[channel_idx] + beta[channel_idx];
}

torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    int batch_size = x.size(0);
    int out_features = x.size(1);
    auto out = torch::empty_like(x);
    const int block_size = 256;
    const int grid_size = (batch_size * out_features + block_size - 1) / block_size;
    groupnorm_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), batch_size, out_features, num_groups, eps);
    return out;
}

__global__ void min_bias_kernel(const float* x, float* out, const float* bias, int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;
    
    float min_val = x[idx * out_features];
    for (int j = 1; j < out_features; ++j) {
        float val = x[idx * out_features + j];
        if (val < min_val) min_val = val;
    }
    for (int j = 0; j < out_features; ++j) {
        out[idx * out_features + j] = min_val + bias[j];
    }
}

torch::Tensor min_bias_cuda(torch::Tensor x, torch::Tensor bias) {
    int batch_size = x.size(0);
    int out_features = x.size(1);
    auto out = torch::zeros({batch_size, out_features}, x.options());
    const int block_size = 256;
    const int grid_size = (batch_size + block_size - 1) / block_size;
    min_bias_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), bias.data_ptr<float>(), batch_size, out_features);
    return out;
}
"""

cpp_source = """
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
torch::Tensor min_bias_cuda(torch::Tensor x, torch::Tensor bias);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["gemm_cuda", "groupnorm_cuda", "min_bias_cuda"],
    verbose=True,
    extra_cflags=["-O3", "-std=c++14"],
    extra_ldflags=["-lcudart"]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.group_norm_weight = nn.Parameter(torch.randn(out_features))
        self.group_norm_bias = nn.Parameter(torch.randn(out_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.eps = 1e-5

    def forward(self, x):
        x = custom_ops.gemm_cuda(x, self.gemm_weight)
        x = custom_ops.groupnorm_cuda(x, self.group_norm_weight, self.group_norm_bias, self.num_groups, self.eps)
        x = custom_ops.min_bias_cuda(x, self.bias.view(-1))
        return x.view(x.size(0), 1, 1, x.size(1))