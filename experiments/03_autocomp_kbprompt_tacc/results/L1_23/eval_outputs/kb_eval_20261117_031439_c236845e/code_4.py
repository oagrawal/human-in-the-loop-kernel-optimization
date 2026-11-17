import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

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

    // 1. Compute local max over the row chunk
    T local_max = -INFINITY;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // 2. Warp-level reduction for max (0 synchronizations)
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        T val = __shfl_down_sync(0xFFFFFFFF, local_max, offset);
        if (val > local_max) local_max = val;
    }

    extern __shared__ char shared_mem[];
    T* s_partial_max = reinterpret_cast<T*>(shared_mem);
    T* s_partial_sum = s_partial_max + (blockDim.x + 31) / 32;

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    // 3. Store partial max and synchronize between warps
    if (lane_id == 0) {
        s_partial_max[warp_id] = local_max;
    }
    __syncthreads(); // Sync 1: Ensure all warps have written partial max

    // 4. Compute global max (only thread 0 of warp 0)
    T global_max = s_partial_max[0];
    if (warp_id == 0 && lane_id == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        for (int w = 1; w < num_warps; ++w) {
            if (s_partial_max[w] > global_max) global_max = s_partial_max[w];
        }
    }
    // Broadcast global_max to all threads in the block via warp shuffle
    global_max = __shfl_sync(0xFFFFFFFF, global_max, 0);

    // 5. Compute sum of exp(val - global_max)
    T local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_sum += expf(row_ptr[i] - global_max);
    }

    // 6. Warp-level reduction for sum (0 synchronizations)
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        T val = __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        local_sum += val;
    }

    // 7. Store partial sum and synchronize between warps
    if (lane_id == 0) {
        s_partial_sum[warp_id] = local_sum;
    }
    __syncthreads(); // Sync 2: Ensure all warps have written partial sum

    // 8. Compute global sum (only thread 0 of warp 0)
    T global_sum = s_partial_sum[0];
    if (warp_id == 0 && lane_id == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        for (int w = 1; w < num_warps; ++w) {
            global_sum += s_partial_sum[w];
        }
    }
    // Broadcast global_sum to all threads
    global_sum = __shfl_sync(0xFFFFFFFF, global_sum, 0);

    // 9. Normalize output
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

    // Fixed block size of 256 threads (multiple of 32) for optimal A100 occupancy
    int block_size = 256;
    int grid_size = batch_size;
    
    // Only need shared memory for per-warp partials, not per-thread
    int num_warps = (block_size + 31) / 32;
    size_t shared_mem_size = 2 * num_warps * sizeof(float);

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
