import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

hinge_loss_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* sum_output, int N, int M) {
    __shared__ float sdata[256];
    
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_elements = N * M;
    
    float sum = 0.0f;
    
    for (unsigned int i = idx; i < total_elements; i += blockDim.x * gridDim.x) {
        int n = i / M;
        int m = i % M;
        
        float pred = predictions[n * M + m];
        float target = targets[n];
        
        float val = 1.0f - pred * target;
        if (val < 0.0f) val = 0.0f;
        
        sum += val;
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(sum_output, sdata[0]);
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto N = predictions.size(0);
    auto M = predictions.size(1);
    auto sum_output = torch::zeros({1}, predictions.options());
    
    const int block_size = 256;
    const int num_blocks = (N * M + block_size - 1) / block_size;
    
    hinge_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), sum_output.data_ptr<float>(), N, M);
    
    return sum_output;
}
"""

hinge_loss_cpp_source = (
    "torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);"
)

hinge_loss = load_inline(
    name="hinge_loss",
    cpp_sources=hinge_loss_cpp_source,
    cuda_sources=hinge_loss_source,
    functions=["hinge_loss_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        
    def forward(self, predictions, targets):
        sum_val = hinge_loss.hinge_loss_cuda(predictions, targets)
        return sum_val / predictions.numel()