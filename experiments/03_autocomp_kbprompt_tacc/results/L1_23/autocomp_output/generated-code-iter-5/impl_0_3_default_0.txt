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

    float* out_ptr = out + row * dim;

    // Optimization 1: Cache redundantly computed data in shared memory
    // Allocate shared memory for the input row and a small reduction buffer
    extern __shared__ float smem[];
    float* s_row = smem;
    float* s_partial = smem + dim;

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    // 1. Load entire row into shared memory (vectorized)
    const float4* row_ptr_f4 = reinterpret_cast<const float4*>(x + row * dim);
    float4* s_row_f4 = reinterpret_cast<float4*>(s_row);
    int i = threadIdx.x * 4;
    while (i < dim) {
        s_row_f4[i/4] = row_ptr_f4[i/4];
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        s_row[i] = x[row * dim + i];
    }
    __syncthreads();

    // 2. Pass 1: Find maximum value in the row (operates on shared memory now)
    float local_max = -INFINITY;
    i = threadIdx.x * 4;
    float4 vec;
    while (i < dim) {
        vec = s_row_f4[i/4];
        if (vec.x > local_max) local_max = vec.x;
        if (vec.y > local_max) local_max = vec.y;
        if (vec.z > local_max) local_max = vec.z;
        if (vec.w > local_max) local_max = vec.w;
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        float val = s_row[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level reduction for max using shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // Inter-warp reduction for max using shared memory
    if (lane_id == 0) {
        s_partial[warp_id] = local_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_max = (lane_id < warps_per_block) ? s_partial[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) {
            s_partial[0] = warp_max;
        }
    }
    __syncthreads();

    float global_max = s_partial[0];
    __syncthreads();

    // 3. Pass 2: Compute exp(val - global_max) and reduce sum (operates on shared memory)
    float local_sum = 0.0f;
    i = threadIdx.x * 4;
    while (i < dim) {
        vec = s_row_f4[i/4];
        local_sum += expf(vec.x - global_max);
        local_sum += expf(vec.y - global_max);
        local_sum += expf(vec.z - global_max);
        local_sum += expf(vec.w - global_max);
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        float val = s_row[i];
        local_sum += expf(val - global_max);
    }

    // Warp-level reduction for sum using shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // Inter-warp reduction for sum using shared memory
    if (lane_id == 0) {
        s_partial[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float warp_sum = (lane_id < warps_per_block) ? s_partial[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) {
            s_partial[0] = warp_sum;
        }
    }
    __syncthreads();

    float global_sum = s_partial[0];
    __syncthreads();

    // 4. Pass 3: Compute final softmax output (operates on shared memory)
    float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
    i = threadIdx.x * 4;
    float4 out_vec;
    while (i < dim) {
        vec = s_row_f4[i/4];
        out_vec.x = expf(vec.x - global_max) / global_sum;
        out_vec.y = expf(vec.y - global_max) / global_sum;
        out_vec.z = expf(vec.z - global_max) / global_sum;
        out_vec.w = expf(vec.w - global_max) / global_sum;
        out_ptr_f4[i/4] = out_vec;
        i += blockDim.x * 4;
    }
    for (; i < dim; i += blockDim.x) {
        float val = s_row[i];
        out_ptr[i] = expf(val - global_max) / global_sum;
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
    
    // Dynamic shared memory: row data + small buffer for inter-warp reductions
    size_t shared_mem_size = dim * sizeof(float) + 256 * sizeof(float);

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
