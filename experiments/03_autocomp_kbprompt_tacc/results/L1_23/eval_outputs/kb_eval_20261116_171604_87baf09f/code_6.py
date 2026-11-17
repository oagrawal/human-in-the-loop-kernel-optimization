import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Warp-level reduction for maximum value
__device__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp-level reduction for sum
__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    // Shared memory: s_max[blockDim.x] + s_sum[blockDim.x]
    extern __shared__ float s_mem[];
    float* s_max = s_mem;
    float* s_sum = s_max + blockDim.x;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Find local maximum
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[i]);
    }

    // Warp-level max reduction
    local_max = warpReduceMax(local_max);
    // Only lane 0 of each warp writes to shared memory
    s_max[threadIdx.x] = (threadIdx.x % 32 == 0) ? local_max : 0.0f;
    __syncthreads();

    // Block-level max reduction across warps
    if (threadIdx.x < 32) {
        float block_max = s_max[threadIdx.x];
        for (int i = threadIdx.x + 32; i < blockDim.x; i += 32) {
            block_max = fmaxf(block_max, s_max[i]);
        }
        s_max[threadIdx.x] = block_max;
    }
    __syncthreads();
    float global_max = s_max[0];
    __syncthreads();

    // Pass 2: Compute exponentials and local sum
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float exp_val = expf(row_ptr[i] - global_max);
        local_sum += exp_val;
    }

    // Warp-level sum reduction
    local_sum = warpReduceSum(local_sum);
    s_sum[threadIdx.x] = (threadIdx.x % 32 == 0) ? local_sum : 0.0f;
    __syncthreads();

    // Block-level sum reduction across warps
    if (threadIdx.x < 32) {
        float block_sum = s_sum[threadIdx.x];
        for (int i = threadIdx.x + 32; i < blockDim.x; i += 32) {
            block_sum += s_sum[i];
        }
        s_sum[threadIdx.x] = block_sum;
    }
    __syncthreads();
    float global_sum = s_sum[0];
    __syncthreads();

    // Pass 3: Normalize output
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");

    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 256;
    int grid_size = batch_size;
    size_t shared_mem_size = 2 * block_size * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x);"

# Load the custom CUDA extension
module = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    extra_cflags=[''],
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
        Applies Softmax activation to the input tensor using inline CUDA C++.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return module.softmax_cuda(x)
