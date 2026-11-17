import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define BLOCK_SIZE 256

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    extern __shared__ char shared_mem[];
    float* s_partial = reinterpret_cast<float*>(shared_mem);
    
    // Cache row in shared memory if it fits to drastically reduce global memory reads
    const bool use_shared = (dim <= 2048);
    float* s_data = use_shared ? (s_partial + (BLOCK_SIZE / 32)) : nullptr;
    if (use_shared) {
        int idx = threadIdx.x * 4;
        float4 vec;
        while (idx < dim) {
            vec = reinterpret_cast<const float4*>(row_ptr)[idx/4];
            reinterpret_cast<float4*>(s_data)[idx/4] = vec;
            idx += blockDim.x * 4;
        }
        for (int i = (blockDim.x * 4) / 4 * 4; i < dim; ++i) {
            s_data[i] = row_ptr[i];
        }
        __syncthreads();
        row_ptr = s_data;
    }

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    // Pass 1: Find max value in the row
    float local_max = -INFINITY;
    int i = threadIdx.x * 4;
    float4 vec;
    while (i < dim) {
        vec = reinterpret_cast<const float4*>(row_ptr)[i/4];
        if (vec.x > local_max) local_max = vec.x;
        if (vec.y > local_max) local_max = vec.y;
        if (vec.z > local_max) local_max = vec.z;
        if (vec.w > local_max) local_max = vec.w;
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
        float val = row_ptr[i];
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

    // Pass 2: Compute exp(val - global_max), accumulate sum, and cache exp in shared memory
    float local_sum = 0.0f;
    i = threadIdx.x * 4;
    while (i < dim) {
        vec = reinterpret_cast<const float4*>(row_ptr)[i/4];
        float ex = expf(vec.x - global_max);
        float ey = expf(vec.y - global_max);
        float ez = expf(vec.z - global_max);
        float ew = expf(vec.w - global_max);
        local_sum += ex + ey + ez + ew;
        if (use_shared) {
            reinterpret_cast<float4*>(s_data)[i/4] = make_float4(ex, ey, ez, ew);
        }
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
        float val = row_ptr[i];
        float ev = expf(val - global_max);
        local_sum += ev;
        if (use_shared) s_data[i] = ev;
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

    // Pass 3: Compute final softmax output (reads cached exp values if available)
    i = threadIdx.x * 4;
    float4 out_vec;
    while (i < dim) {
        if (use_shared) {
            vec = reinterpret_cast<float4*>(s_data)[i/4];
        } else {
            vec = reinterpret_cast<const float4*>(row_ptr)[i/4];
        }
        out_vec.x = vec.x / global_sum;
        out_vec.y = vec.y / global_sum;
        out_vec.z = vec.z / global_sum;
        out_vec.w = vec.w / global_sum;
        reinterpret_cast<float4*>(out_ptr)[i/4] = out_vec;
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
        float val = use_shared ? s_data[i] : row_ptr[i];
        out_ptr[i] = val / global_sum;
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
    // Shared memory: 2048 floats for data + 8 floats for inter-warp reduction
    size_t shared_mem_size = (2048 + 8) * sizeof(float);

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
