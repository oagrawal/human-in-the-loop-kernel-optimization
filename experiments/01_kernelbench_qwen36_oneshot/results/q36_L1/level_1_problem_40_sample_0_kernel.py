import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

layer_norm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* x, const float* weight, const float* bias, float* out, int batch_size, int row_size, float eps) {
    int row_idx = blockIdx.x;
    if (row_idx >= batch_size) return;

    const float* x_row = x + (size_t)row_idx * row_size;
    float* out_row = out + (size_t)row_idx * row_size;
    
    extern __shared__ float sdata[];
    float* partial_sum = sdata;
    float* partial_sum_sq = sdata + blockDim.x;
    
    float sum = 0.0f;
    float sum_sq = 0.0f;
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    for (int i = tid; i < row_size; i += stride) {
        float val = x_row[i];
        sum += val;
        sum_sq += val * val;
    }
    partial_sum[tid] = sum;
    partial_sum_sq[tid] = sum_sq;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sum[tid] += partial_sum[tid + s];
            partial_sum_sq[tid] += partial_sum[tid + s];
        }
        __syncthreads();
    }
    
    float mean = partial_sum[0] / row_size;
    float var = partial_sum_sq[0] / row_size - mean * mean;
    var = fmaxf(var, 0.0f);
    float inv_std = rsqrtf(var + eps);
    
    for (int i = tid; i < row_size; i += stride) {
        float val = x_row[i];
        float normed = (val - mean) * inv_std;
        out_row[i] = normed * weight[i] + bias[i];
    }
}

torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps) {
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int row_size = x.numel() / batch_size;
    
    const int block_size = 256;
    const int shared_mem_size = 2 * block_size * sizeof(float);
    
    layer_norm_kernel<<<batch_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), 
        weight.data_ptr<float>(), 
        bias.data_ptr<float>(), 
        out.data_ptr<float>(), 
        batch_size, 
        row_size, 
        eps
    );
    
    return out;
}
"""

layer_norm_cpp_source = "torch::Tensor layer_norm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps);"

layer_norm = load_inline(
    name="layer_norm",
    cpp_sources=layer_norm_cpp_source,
    cuda_sources=layer_norm_source,
    functions=["layer_norm_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.num_features = 1
        for s in normalized_shape:
            self.num_features *= s
        self.weight = nn.Parameter(torch.ones(self.num_features))
        self.bias = nn.Parameter(torch.zeros(self.num_features))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm.layer_norm_cuda(x, self.weight, self.bias, self.eps)