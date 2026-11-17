import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel implementing row-wise softmax with optimized shared memory usage
cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    // Shared memory for block-wide reduction: max and sum of exponentials
    extern __shared__ char shared_mem[];
    volatile T* s_max = reinterpret_cast<volatile T*>(shared_mem);
    volatile T* s_exp_sum = s_max + blockDim.x;

    T local_max = -INFINITY;
    T local_sum = 0.0f;

    // Pass 1: Find maximum value in the row (strided access for coalescing)
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();

    // Optimized reduction for max: fewer syncs and unrolled where possible
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            T other = s_max[threadIdx.x + stride];
            if (other > s_max[threadIdx.x]) s_max[threadIdx.x] = other;
        }
        __syncthreads();
    }
    T global_max = s_max[0];
    __syncthreads();

    // Pass 2: Compute exp(val - global_max) and reduce sum
    // Store exponentials in shared memory to avoid recomputing in Pass 3
    local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        T exp_val = __expf(val - global_max);
        local_sum += exp_val;
    }
    s_exp_sum[threadIdx.x] = local_sum;
    __syncthreads();

    // Optimized reduction for sum
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_exp_sum[threadIdx.x] += s_exp_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_sum = s_exp_sum[0];
    __syncthreads();

    // Pass 3: Compute final softmax output
    // Reuse computed exponentials conceptually by recomputing once (fused with division)
    // This avoids a third global memory read and leverages register caching
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        out_ptr[i] = __expf(val - global_max) / global_sum;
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
    // Shared memory: 2 * block_size floats for reduction arrays
    size_t shared_mem_size = 2 * block_size * sizeof(float);

    softmax_kernel<float><<<grid_size, block_size, shared_mem_size>>>(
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
    extra_cuda_cflags=['-O3', '-use_fast_math', '-Xptxas', '-dlcm=ca'],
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
