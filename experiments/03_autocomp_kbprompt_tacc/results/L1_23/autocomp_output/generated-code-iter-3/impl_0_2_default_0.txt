import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size || dim <= 0) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    extern __shared__ char shared_mem[];
    T* s_data = reinterpret_cast<T*>(shared_mem);

    // Pass 1: Find maximum value in the row
    T local_max = -INFINITY;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Intra-warp shuffle reduction for max
    for (int mask = blockDim.x / 2; mask >= 32; mask >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, mask));
    }

    // Store warp results to shared memory
    __syncthreads();
    s_data[threadIdx.x] = local_max;
    __syncthreads();

    // Reduce first warp using shuffles
    if (threadIdx.x < 32) {
        local_max = -INFINITY;
        for (int i = threadIdx.x; i < blockDim.x; i += 32) {
            local_max = max(local_max, s_data[i]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, mask));
        }
        if (threadIdx.x == 0) s_data[0] = local_max;
    }
    __syncthreads();
    T global_max = s_data[0];

    // Pass 2: Compute exp, accumulate sum
    T local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T exp_val = expf(row_ptr[i] - global_max);
        local_sum += exp_val;
    }

    // Intra-warp shuffle reduction for sum
    for (int mask = blockDim.x / 2; mask >= 32; mask >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, mask);
    }

    // Store warp results to shared memory
    __syncthreads();
    s_data[threadIdx.x] = local_sum;
    __syncthreads();

    // Reduce first warp using shuffles
    if (threadIdx.x < 32) {
        local_sum = 0.0f;
        for (int i = threadIdx.x; i < blockDim.x; i += 32) {
            local_sum += s_data[i];
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, mask);
        }
        if (threadIdx.x == 0) s_data[0] = local_sum;
    }
    __syncthreads();
    T global_sum = s_data[0];

    // Pass 3: Compute final softmax output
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
    size_t shared_mem_size = block_size * sizeof(float);

    softmax_kernel<float><<<grid_size, block_size, shared_mem_size>>>(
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
