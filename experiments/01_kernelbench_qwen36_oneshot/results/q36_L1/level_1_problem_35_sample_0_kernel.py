import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void group_norm_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ mean,
    float* __restrict__ var,
    int N, int G, int K, int S,
    float eps
) {
    int n = blockIdx.y;
    int g = blockIdx.x;
    
    int total = K * S;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    extern __shared__ float sdata[];
    float* s_sum = sdata;
    float* s_sq = &sdata[blockDim.x];
    
    float sum = 0.0f;
    float sq_sum = 0.0f;
    
    for (int i = tid; i < total; i += stride) {
        int k = i / S;
        int s = i % S;
        int idx = n * (G * K) * S + (g * K + k) * S + s;
        float val = x[idx];
        sum += val;
        sq_sum += val * val;
    }
    
    s_sum[tid] = sum;
    s_sq[tid] = sq_sum;
    __syncthreads();
    
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
            s_sq[tid] += s_sq[tid + offset];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float m = s_sum[0] / total;
        float v = s_sq[0] / total - m * m;
        if (v < 0.0f) v = 0.0f;
        mean[n * G + g] = m;
        var[n * G + g] = v + eps;
    }
}

__global__ void group_norm_apply_kernel(
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ var,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int N, int G, int K, int S,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * G * K * S;
    
    if (idx < total) {
        int n = idx / (G * K * S);
        int rem = idx % (G * K * S);
        int g = rem / (K * S);
        rem = rem % (K * S);
        int k = rem / S;
        int s = rem % S;
        
        int c = g * K + k;
        int linear_idx = n * C * S + c * S + s;
        
        float val = x[linear_idx];
        float m = mean[n * G + g];
        float v = var[n * G + g];
        
        float norm = (val - m) / sqrtf(v);
        float res = gamma[c] * norm + beta[c];
        
        out[linear_idx] = res;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(gamma.is_cuda(), "gamma must be on CUDA");
    TORCH_CHECK(beta.is_cuda(), "beta must be on CUDA");
    TORCH_CHECK(x.dim() >= 3, "x must have at least 3 dimensions");
    
    auto N = x.size(0);
    auto C = x.size(1);
    auto H_W = 1;
    for (int i = 2; i < x.dim(); ++i) H_W *= x.size(i);
    
    auto G = num_groups;
    auto K = C / G;
    auto S = H_W;
    
    TORCH_CHECK(C % G == 0, "num_channels must be divisible by num_groups");
    
    auto out = torch::empty_like(x);
    auto mean = torch::empty({N, G}, x.options());
    auto var = torch::empty({N, G}, x.options());
    
    int block_size = 256;
    dim3 block(block_size);
    dim3 grid(G, N);
    
    int shared_mem = 2 * block_size * sizeof(float);
    group_norm_stats_kernel<<<grid, block, shared_mem>>>(
        x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(),
        N, G, K, S, eps
    );
    
    int total_elements = N * C * H_W;
    int apply_blocks = (total_elements + block_size - 1) / block_size;
    group_norm_apply_kernel<<<apply_blocks, block>>>(
        x.data_ptr<float>(), mean.data_ptr<float>(), var.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(), out.data_ptr<float>(),
        N, G, K, S, C
    );
    
    return out;
}
"""

cpp_source = "torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);"

group_norm_cuda = load_inline(
    name="group_norm_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["group_norm_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int) -> None:
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)
        self.eps = self.gn.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        gamma = self.gn.weight
        beta = self.gn.bias
        return group_norm_cuda.group_norm_cuda(x, gamma, beta, self.gn.num_groups, self.eps)