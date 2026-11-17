import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <algorithm>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    extern __shared__ float s_mem[];
    float* s_data = s_mem;
    float* s_exp = s_mem + dim;
    float* s_max = s_mem + dim * 2;
    float* s_sum = s_mem + dim * 2 + 1;

    const int TILE_SIZE = 256;
    int tiles = (dim + TILE_SIZE - 1) / TILE_SIZE;

    float local_max = -INFINITY;

    // Pass 1: Find global maximum over the row
    for (int t = 0; t < tiles; ++t) {
        int start = t * TILE_SIZE;
        int count = min(TILE_SIZE, dim - start);

        // Load tile into shared memory
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            s_data[i] = row_ptr[start + i];
        }
        __syncthreads();

        // Compute tile max
        float tile_max = -INFINITY;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            if (s_data[i] > tile_max) tile_max = s_data[i];
        }
        // Warp-level reduction
        for (int offset = 16; offset > 0; offset >>= 1) {
            tile_max = max(tile_max, __shfl_down_sync(0xFFFFFFFF, tile_max, offset));
        }
        if (threadIdx.x == 0) s_max[0] = tile_max;
        __syncthreads();
        
        if (threadIdx.x == 0) local_max = max(local_max, s_max[0]);
        __syncthreads();
    }

    // Finalize global max across threads
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (threadIdx.x == 0) s_max[0] = local_max;
    __syncthreads();
    float global_max = s_max[0];
    __syncthreads();

    // Pass 2: Compute exp, cache it, reduce sum
    float local_sum = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        int start = t * TILE_SIZE;
        int count = min(TILE_SIZE, dim - start);

        // Load tile again from global memory
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            s_data[i] = row_ptr[start + i];
        }
        __syncthreads();

        // Compute exp and cache in shared memory
        float tile_sum = 0.0f;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            float val = s_data[i];
            float e = expf(val - global_max);
            s_exp[i] = e;
            tile_sum += e;
        }
        __syncthreads();

        // Warp-level sum reduction
        for (int offset = 16; offset > 0; offset >>= 1) {
            tile_sum += __shfl_down_sync(0xFFFFFFFF, tile_sum, offset);
        }
        if (threadIdx.x == 0) s_sum[0] = tile_sum;
        __syncthreads();
        
        if (threadIdx.x == 0) local_sum += s_sum[0];
        __syncthreads();
    }

    // Finalize global sum across threads
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (threadIdx.x == 0) s_sum[0] = local_sum;
    __syncthreads();
    float global_sum = s_sum[0];
    __syncthreads();

    // Output pass: Scale cached exp values
    for (int t = 0; t < tiles; ++t) {
        int start = t * TILE_SIZE;
        int count = min(TILE_SIZE, dim - start);

        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            out_ptr[start + i] = s_exp[i] / global_sum;
        }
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
    size_t shared_mem_size = (dim * 2 + 2) * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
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
