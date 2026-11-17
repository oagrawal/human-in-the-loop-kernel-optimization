import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <math.h>

__global__ void softmax_kernel(const float* input, float* output, int batch_size, int dim) {
    int row_idx = blockIdx.x;
    if (row_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int elements_per_thread = (dim + num_threads - 1) / num_threads;

    // Thread-local online max/sum for numerical stability
    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Compute local max and sum with grid-stride loop
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = row_idx * dim + tid + i * num_threads;
        if (idx < (row_idx + 1) * dim) {
            float val = input[idx];
            float new_max = fmaxf(local_max, val);
            local_sum *= expf(local_max - new_max);
            local_sum += expf(val - new_max);
            local_max = new_max;
        }
    }

    // Shared memory for block-level reduction
    extern __shared__ float s_data[];
    float* s_max = s_data;
    float* s_sum = s_data + num_threads;

    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    __syncthreads();

    // Parallel reduction across threads in the block
    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other_max = s_max[tid + stride];
            float other_sum = s_sum[tid + stride];
            float new_max = fmaxf(s_max[tid], other_max);
            s_sum[tid] = s_sum[tid] * expf(s_max[tid] - new_max) + other_sum * expf(other_max - new_max);
            s_max[tid] = new_max;
        }
        __syncthreads();
    }

    // Broadcast global max and sum to all threads
    float g_max = s_max[0];
    float g_sum = s_sum[0];

    // Pass 2: Compute softmax output
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = row_idx * dim + tid + i * num_threads;
        if (idx < (row_idx + 1) * dim) {
            output[idx] = expf(input[idx] - g_max) / g_sum;
        }
    }
}
"""

cpp_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

torch::Tensor softmax_custom(torch::Tensor x) {
    x = x.contiguous();
    auto output = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 256;
    int grid_size = batch_size;
    size_t shared_mem_size = block_size * 2 * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim
    );
    return output;
}
"""

# Compile the inline CUDA code for custom softmax
softmax_ext = load_inline(
    name='softmax_ext',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['softmax_custom'],
    extra_cuda_cflags=['-O3']
)


class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return softmax_ext.softmax_custom(x)
