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
    if (row >= batch_size) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    // Shared memory for the row data
    extern __shared__ char shared_mem[];
    T* s_data = reinterpret_cast<T*>(shared_mem);

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    // Load data into shared memory exactly once
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        s_data[i] = row_ptr[i];
    }
    __syncthreads();

    T local_max = -INFINITY;
    T local_sum = 0.0f;

    // Pass 1: Find maximum value in the row (using shared memory)
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = s_data[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level reduction for max using shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // Inter-warp reduction for max using shared memory
    if (lane_id == 0) {
        s_data[warp_id] = local_max;
    }
    __syncthreads();

    // Finalize max reduction
    if (warp_id == 0) {
        T warp_max = (lane_id < warps_per_block) ? s_data[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) {
            s_data[0] = warp_max;
        }
    }
    __syncthreads();

    T global_max = s_data[0];
    __syncthreads();

    // Pass 2: Compute exp(val - global_max) and reduce sum (using shared memory)
    local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = s_data[i];
        T exp_val = expf(val - global_max);
        local_sum += exp_val;
    }

    // Warp-level reduction for sum using shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // Inter-warp reduction for sum using shared memory
    if (lane_id == 0) {
        s_data[warp_id] = local_sum;
    }
    __syncthreads();

    // Finalize sum reduction
    if (warp_id == 0) {
        T warp_sum = (lane_id < warps_per_block) ? s_data[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) {
            s_data[0] = warp_sum;
        }
    }
    __syncthreads();

    T global_sum = s_data[0];
    __syncthreads();

    // Pass 3: Compute final softmax output (using shared memory)
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = expf(s_data[i] - global_max) / global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");

    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    
    // Use 1024 threads per block for better A100 occupancy and larger shared memory tiles
    int block_size = 1024;
    int grid_size = batch_size;
    
    // Allocate shared memory for the row data. 
    // A100 supports up to 48KB shared memory per block. 
    // Allocating exactly dim * sizeof(float) safely handles typical dimensions 
    // while staying within hardware limits.
    size_t shared_mem_size = dim * sizeof(float);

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
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
