import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

kl_div_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void kl_div_row_kernel(const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ row_sums, int N, int M) {
    int idx = blockIdx.x;
    if (idx >= N) return;
    
    const float* pred_row = predictions + idx * M;
    const float* tgt_row = targets + idx * M;
    
    __shared__ float sdata[512];
    
    float sum = 0.0f;
    for (int i = threadIdx.x; i < M; i += 512) {
        float t = tgt_row[i];
        float p = pred_row[i];
        sum += t * (logf(t) - logf(p));
    }
    
    sdata[threadIdx.x] = sum;
    __syncthreads();
    
    for (unsigned int s = 512 / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        row_sums[idx] = sdata[0];
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto N = predictions.size(0);
    auto M = predictions.size(1);
    
    auto row_sums = torch::empty({N}, predictions.options());
    
    const int block_size = 512;
    kl_div_row_kernel<<<N, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), row_sums.data_ptr<float>(), N, M);
    
    auto total_sum = row_sums.sum();
    return total_sum / (float)N;
}
"""

kl_div_cuda_cpp = "torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);"

kl_div = load_inline(
    name="kl_div_cuda",
    cpp_sources=kl_div_cuda_cpp,
    cuda_sources=kl_div_cuda_source,
    functions=["kl_div_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        return kl_div.kl_div_cuda(predictions.contiguous(), targets.contiguous())