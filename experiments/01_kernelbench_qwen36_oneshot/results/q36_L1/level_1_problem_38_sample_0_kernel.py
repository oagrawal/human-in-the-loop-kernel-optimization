import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

l1_normalize_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void l1_normalize_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;
    
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float sum = 0.0f;
    
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += fabsf(x[row * dim + i]);
    }
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float scale = dim / sdata[0];
        float* out_row = out + row * dim;
        const float* x_row = x + row * dim;
        for (int i = tid; i < dim; i += blockDim.x) {
            out_row[i] = x_row[i] * scale;
        }
    }
}

torch::Tensor l1_normalize_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 256;
    int grid_size = batch_size;
    
    l1_normalize_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim);
    return out;
}
"""

l1_normalize_cpp_source = (
    "torch::Tensor l1_normalize_cuda(torch::Tensor x);"
)

l1_norm = load_inline(
    name="l1_norm",
    cpp_sources=l1_normalize_cpp_source,
    cuda_sources=l1_normalize_cuda_source,
    functions=["l1_normalize_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1_norm = l1_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l1_norm.l1_normalize_cuda(x)