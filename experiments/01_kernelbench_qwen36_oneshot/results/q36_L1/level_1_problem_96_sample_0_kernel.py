import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

smooth_l1_loss_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void smooth_l1_loss_kernel(const float* pred, const float* target, float* out, int n) {
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    float sum = 0.0f;
    
    for (int idx = i; idx < n; idx += blockDim.x * gridDim.x * 2) {
        float diff = pred[idx] - target[idx];
        float abs_diff = fabsf(diff);
        float loss = (abs_diff < 1.0f) ? (0.5f * diff * diff) : (abs_diff - 0.5f);
        sum += loss;
    }
    for (int idx = i + blockDim.x; idx < n; idx += blockDim.x * gridDim.x * 2) {
        float diff = pred[idx] - target[idx];
        float abs_diff = fabsf(diff);
        float loss = (abs_diff < 1.0f) ? (0.5f * diff * diff) : (abs_diff - 0.5f);
        sum += loss;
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
        atomicAdd(out, sdata[0]);
    }
}

torch::Tensor smooth_l1_loss_cuda(torch::Tensor pred, torch::Tensor target) {
    int n = pred.numel();
    auto out = torch::empty({}, pred.options());
    float* out_ptr = out.data_ptr<float>();
    out_ptr[0] = 0.0f;
    
    const int block_size = 256;
    int grid_size = std::min(65536, (n + 2 * block_size - 1) / (2 * block_size));
    
    smooth_l1_loss_kernel<<<grid_size, block_size>>>(pred.data_ptr<float>(), target.data_ptr<float>(), out_ptr, n);
    
    out = out / n;
    return out;
}
"""

smooth_l1_loss_cpp = (
    "torch::Tensor smooth_l1_loss_cuda(torch::Tensor pred, torch::Tensor target);"
)

smooth_l1_loss = load_inline(
    name="smooth_l1_loss",
    cpp_sources=smooth_l1_loss_cpp,
    cuda_sources=smooth_l1_loss_source,
    functions=["smooth_l1_loss_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_loss.smooth_l1_loss_cuda(predictions, targets)