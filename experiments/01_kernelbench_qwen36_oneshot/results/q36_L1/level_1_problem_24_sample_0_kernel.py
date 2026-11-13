import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

log_softmax_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define BLOCK_SIZE 1024

__global__ void log_softmax_kernel(const float* x, float* out, int dim, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    int row_offset = batch_idx * dim;
    
    __shared__ float s_max[BLOCK_SIZE];
    __shared__ float s_sum[BLOCK_SIZE];
    
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    
    // Grid-stride loop to process all elements in the row
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = x[row_offset + i];
        float new_max = fmaxf(local_max, val);
        local_sum = local_sum * expf(local_max - new_max) + expf(val - new_max);
        local_max = new_max;
    }
    
    s_max[threadIdx.x] = local_max;
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();
    
    // Parallel reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float other_max = s_max[threadIdx.x + stride];
            float other_sum = s_sum[threadIdx.x + stride];
            
            float new_max = fmaxf(s_max[threadIdx.x], other_max);
            float new_sum = s_sum[threadIdx.x] * expf(s_max[threadIdx.x] - new_max) + 
                            other_sum * expf(other_max - new_max);
            
            s_max[threadIdx.x] = new_max;
            s_sum[threadIdx.x] = new_sum;
        }
        __syncthreads();
    }
    
    // Compute final log-sum-exp and broadcast
    if (threadIdx.x == 0) {
        s_max[0] = s_max[0]; // block max
        s_sum[0] = logf(s_sum[0]); // log(sum(exp(x - max)))
    }
    __syncthreads();
    
    float max_val = s_max[0];
    float log_z_val = s_sum[0];
    
    // Write final output
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out[row_offset + i] = x[row_offset + i] - max_val - log_z_val;
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor x) {
    auto batch_size = x.size(0);
    auto dim = x.size(1);
    auto out = torch::empty_like(x);
    
    log_softmax_kernel<<<batch_size, BLOCK_SIZE>>>(x.data_ptr<float>(), out.data_ptr<float>(), dim, batch_size);
    
    return out;
}
"""

log_softmax_cpp_source = (
    "torch::Tensor log_softmax_cuda(torch::Tensor x);"
)

log_softmax_module = load_inline(
    name="log_softmax_cuda",
    cpp_sources=log_softmax_cpp_source,
    cuda_sources=log_softmax_cuda_source,
    functions=["log_softmax_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1) -> None:
        super().__init__()
        self.dim = dim
        self.log_softmax_fn = log_softmax_module.log_softmax_cuda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_softmax_fn(x)