import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

// Warp-level reduction for maximum using shuffle primitives
template <typename T>
__device__ T warpReduceMax(T val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = max(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp-level reduction for sum using shuffle primitives
template <typename T>
__device__ T warpReduceSum(T val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    // Thread-local accumulators
    T local_max = -INFINITY;
    T local_sum = 0.0f;

    // Find local maximum across all elements assigned to this thread
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level reduction for max (no shared memory, no __syncthreads)
    local_max = warpReduceMax(local_max);
    // Broadcast the warp leader's result to all threads in the warp
    T global_max = __shfl_sync(0xffffffff, local_max, 0);

    // Reset local sum and compute exponentials
    local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T exp_val = expf(row_ptr[i] - global_max);
        local_sum += exp_val;
    }

    // Warp-level reduction for sum
    local_sum = warpReduceSum(local_sum);
    // Broadcast the warp leader's result to all threads in the warp
    T global_sum = __shfl_sync(0xffffffff, local_sum, 0);

    // Normalize and write output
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

    // Fixed block size of 256 is optimal for A100 and ensures warp alignment
    int block_size = 256;
    int grid_size = batch_size;

    softmax_kernel<float><<<grid_size, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x);"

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
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
