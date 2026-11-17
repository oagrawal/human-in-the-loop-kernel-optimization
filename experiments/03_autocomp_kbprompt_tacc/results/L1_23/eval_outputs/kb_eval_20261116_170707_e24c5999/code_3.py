import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* input, float* output, int dim, int batch_size) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Pass 1: Find row-wise maximum
    float local_max = -1e38f;
    for (int i = tid; i < dim; i += stride) {
        float val = input[row * dim + i];
        if (val > local_max) local_max = val;
    }
    sdata[tid] = local_max;
    __syncthreads();

    // Parallel reduction for max
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] > sdata[tid])
                sdata[tid] = sdata[tid + s];
        }
        __syncthreads();
    }
    float max_val = sdata[0];

    // Pass 2: Compute exp and row-wise sum
    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += stride) {
        float val = expf(input[row * dim + i] - max_val);
        local_sum += val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    // Parallel reduction for sum
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float sum = sdata[0];

    // Pass 3: Normalize output
    for (int i = tid; i < dim; i += stride) {
        output[row * dim + i] = expf(input[row * dim + i] - max_val) / sum;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input tensor must be float32");
    if (!x.is_contiguous()) x = x.contiguous();

    int batch_size = x.size(0);
    int dim = x.size(1);
    auto output = torch::empty_like(x);

    int block = 256;
    int grid = batch_size;
    
    // Dynamic shared memory: 2 * blockDim.x floats (for max and sum reduction)
    softmax_kernel<<<grid, block, block * 2 * sizeof(float), 0>>>(
        x.data_ptr<float>(), output.data_ptr<float>(), dim, batch_size);
        
    return output;
}
"""

# Load the custom CUDA extension inline
softmax_ext = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom optimized CUDA kernel.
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
        return softmax_ext.softmax_cuda(x)
