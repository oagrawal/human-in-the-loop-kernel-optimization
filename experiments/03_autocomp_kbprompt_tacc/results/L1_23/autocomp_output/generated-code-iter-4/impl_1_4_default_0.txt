import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    // Optimization 2: Cache redundantly computed data in shared memory
    // We store exp(val - global_max) in shared memory to avoid recomputing it
    // for the sum reduction and final output division.
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int warps_per_block = blockDim.x / 32;
    int elements_per_thread = (dim + blockDim.x - 1) / blockDim.x;

    // Pass 1: Find maximum value in the row
    float local_max = -INFINITY;
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < dim) {
            float val = row_ptr[idx];
            if (val > local_max) local_max = val;
        }
    }

    // Warp-level reduction for max
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // Inter-warp reduction for max
    if (lane_id == 0) {
        s_data[warp_id] = local_max;
    }
    __syncthreads();

    float global_max = -INFINITY;
    if (warp_id == 0) {
        float warp_max = (lane_id < warps_per_block) ? s_data[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) {
            s_data[0] = warp_max;
        }
    }
    __syncthreads();
    global_max = s_data[0];
    __syncthreads();

    // Pass 2: Cache exp(val - global_max) in shared memory (computed exactly once)
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < dim) {
            s_data[idx] = expf(row_ptr[idx] - global_max);
        }
    }
    __syncthreads();

    // Pass 3: Compute sum from cached shared memory
    float local_sum = 0.0f;
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < dim) {
            local_sum += s_data[idx];
        }
    }

    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // Inter-warp reduction for sum (stored at offset to avoid overlap with exp cache)
    if (lane_id == 0) {
        s_data[warp_id + dim] = local_sum;
    }
    __syncthreads();

    float global_sum = 0.0f;
    if (warp_id == 0) {
        for (int i = 0; i < warps_per_block; ++i) {
            global_sum += s_data[i + dim];
        }
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            global_sum += __shfl_down_sync(0xFFFFFFFF, global_sum, offset);
        }
        s_data[0] = global_sum;
    }
    __syncthreads();
    global_sum = s_data[0];
    __syncthreads();

    // Pass 4: Write output directly from cached shared memory
    for (int i = 0; i < elements_per_thread; ++i) {
        int idx = tid * elements_per_thread + i;
        if (idx < dim) {
            out_ptr[idx] = s_data[idx] / global_sum;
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
    
    // Shared memory: dim floats for exp cache + warps_per_block floats for sum reduction
    size_t shared_mem_size = (dim + block_size / 32 + 63) * sizeof(float);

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
