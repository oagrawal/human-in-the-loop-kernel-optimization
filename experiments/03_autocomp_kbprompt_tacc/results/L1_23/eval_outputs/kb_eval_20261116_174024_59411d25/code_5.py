import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

// Helper to load float4 if aligned and dim allows
__device__ __forceinline__ void load_vec(const float* __restrict__ ptr, int idx, float& x, float& y, float& z, float& w, int dim) {
    int i = idx * 4;
    if (i + 3 < dim) {
        float4 v = __ldg(reinterpret_cast<const float4*>(ptr + i));
        x = v.x; y = v.y; z = v.z; w = v.w;
    } else if (i + 2 < dim) {
        float4 v = __ldg(reinterpret_cast<const float4*>(ptr + i));
        x = v.x; y = v.y; z = v.z; w = 0.0f;
    } else if (i + 1 < dim) {
        float4 v = __ldg(reinterpret_cast<const float4*>(ptr + i));
        x = v.x; y = v.y; z = 0.0f; w = 0.0f;
    } else if (i < dim) {
        float4 v = __ldg(reinterpret_cast<const float4*>(ptr + i));
        x = v.x; y = 0.0f; z = 0.0f; w = 0.0f;
    } else {
        x = 0.0f; y = 0.0f; z = 0.0f; w = 0.0f;
    }
}

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    // Shared memory for block reduction
    // We use double size for safety during reduction stages
    extern __shared__ char shared_mem[];
    T* s_partial = reinterpret_cast<T*>(shared_mem);

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    T local_max = -INFINITY;
    T local_sum = 0.0f;

    // Grid-stride loop for Pass 1: Find maximum
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val;
        if (i % 4 == 0 && (i + 3) < dim) {
            // Vectorized load for max pass
            float4 v = __ldg(reinterpret_cast<const float4*>(row_ptr + i));
            val = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        } else {
            val = row_ptr[i];
        }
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

    // Finalize max reduction
    if (warp_id == 0) {
        T warp_max = (lane_id < warps_per_block) ? s_partial[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) {
            s_partial[0] = warp_max;
        }
    }
    __syncthreads();

    T global_max = s_partial[0];
    __syncthreads();

    // Pass 2: Compute exp(val - global_max) and reduce sum
    local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val;
        if (i % 4 == 0 && (i + 3) < dim) {
            float4 v = __ldg(reinterpret_cast<const float4*>(row_ptr + i));
            T e1 = expf(v.x - global_max);
            T e2 = expf(v.y - global_max);
            T e3 = expf(v.z - global_max);
            T e4 = expf(v.w - global_max);
            local_sum += e1 + e2 + e3 + e4;
        } else {
            val = row_ptr[i];
            local_sum += expf(val - global_max);
        }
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

    // Finalize sum reduction
    if (warp_id == 0) {
        T warp_sum = (lane_id < warps_per_block) ? s_partial[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) {
            s_partial[0] = warp_sum;
        }
    }
    __syncthreads();

    T global_sum = s_partial[0];
    __syncthreads();

    // Pass 3: Compute final softmax output
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val;
        if (i % 4 == 0 && (i + 3) < dim) {
            float4 v = __ldg(reinterpret_cast<const float4*>(row_ptr + i));
            float inv_sum = 1.0f / global_sum;
            out_ptr[i + 0] = expf(v.x - global_max) * inv_sum;
            out_ptr[i + 1] = expf(v.y - global_max) * inv_sum;
            out_ptr[i + 2] = expf(v.z - global_max) * inv_sum;
            out_ptr[i + 3] = expf(v.w - global_max) * inv_sum;
        } else {
            val = row_ptr[i];
            out_ptr[i] = expf(val - global_max) / global_sum;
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
    
    // Optimize block size for A100
    int block_size = 256;
    int grid_size = batch_size;
    
    // Shared memory size: 2 * block_size * sizeof(float) for safety
    size_t shared_mem_size = 2 * block_size * sizeof(float);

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
