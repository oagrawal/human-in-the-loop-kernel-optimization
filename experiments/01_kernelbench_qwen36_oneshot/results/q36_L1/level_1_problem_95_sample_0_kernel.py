import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cross_entropy_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void cross_entropy_loss_kernel(const float* predictions, const int64_t* targets, float* total_loss, int batch_size, int num_classes) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* pred_row = predictions + batch_idx * num_classes;
    int64_t target = targets[batch_idx];

    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ float s_correct[256];

    int tid = threadIdx.x;
    int stride = blockDim.x;

    s_max[tid] = -INFINITY;
    s_sum[tid] = 0.0f;
    s_correct[tid] = 0.0f;
    __syncthreads();

    float local_max = -INFINITY;
    for (int i = tid; i < num_classes; i += stride) {
        if (pred_row[i] > local_max) {
            local_max = pred_row[i];
        }
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
            }
        }
        __syncthreads();
    }
    float block_max = s_max[0];
    __syncthreads();

    float local_sum = 0.0f;
    float local_correct = 0.0f;
    for (int i = tid; i < num_classes; i += stride) {
        float exp_val = expf(pred_row[i] - block_max);
        local_sum += exp_val;
        if (i == target) {
            local_correct = pred_row[i] - block_max;
        }
    }
    s_sum[tid] = local_sum;
    s_correct[tid] = local_correct;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_correct[tid] += s_correct[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        float sample_loss = -s_correct[0] + logf(s_sum[0]);
        atomicAdd(total_loss, sample_loss);
    }
}

torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto batch_size = predictions.size(0);
    auto num_classes = predictions.size(1);
    
    auto total_loss = torch::zeros({}, predictions.options());
    
    const int block_size = 256;
    const int num_blocks = batch_size;
    
    cross_entropy_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        total_loss.data_ptr<float>(),
        batch_size,
        num_classes
    );
    
    total_loss = total_loss / batch_size;
    return total_loss;
}
"""

cross_entropy_cpp_source = (
    "torch::Tensor cross_entropy_loss_cuda(torch::Tensor predictions, torch::Tensor targets);"
)

cross_entropy = load_inline(
    name="cross_entropy_loss",
    cpp_sources=cross_entropy_cpp_source,
    cuda_sources=cross_entropy_source,
    functions=["cross_entropy_loss_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.cross_entropy = cross_entropy

    def forward(self, predictions, targets):
        return self.cross_entropy.cross_entropy_loss_cuda(predictions, targets)