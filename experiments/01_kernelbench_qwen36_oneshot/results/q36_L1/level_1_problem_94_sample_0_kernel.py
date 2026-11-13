import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

mse_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void mse_sum_kernel(const float* predictions, const float* targets, float* out_sum, int64_t num_elements) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = blockDim.x * gridDim.x;
    float local_sum = 0.0f;

    for (int64_t i = idx; i < num_elements; i += stride) {
        float diff = predictions[i] - targets[i];
        local_sum += diff * diff;
    }

    // Warp-level reduction using shuffle instructions
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    // Thread 0 of each warp atomically adds the warp sum to the global sum
    if (threadIdx.x % 32 == 0) {
        atomicAdd(out_sum, local_sum);
    }
}

torch::Tensor mse_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int64_t num_elements = predictions.numel();
    auto out_sum = torch::zeros({1}, predictions.options());

    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    mse_sum_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), out_sum.data_ptr<float>(), num_elements);

    return out_sum;
}
"""

mse_cpp = "torch::Tensor mse_loss_cuda(torch::Tensor predictions, torch::Tensor targets);"
mse = load_inline(
    name="mse_loss",
    cpp_sources=mse_cpp,
    cuda_sources=mse_source,
    functions=["mse_loss_cuda"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        sum_sq_diff = mse.mse_loss_cuda(predictions, targets)
        return sum_sq_diff / predictions.numel()