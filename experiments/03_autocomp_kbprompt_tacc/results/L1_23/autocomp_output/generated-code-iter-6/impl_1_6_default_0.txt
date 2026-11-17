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

    extern __shared__ char shared_mem[];
    T* s_max = reinterpret_cast<T*>(shared_mem);
    T* s_sum = s_max + blockDim.x;
    T* s_exp = s_sum + blockDim.x;

    T local_max = -1e30f;
    float local_sum = 0.0f;

    int vec_dim = dim / 4;
    const float4* vec_ptr = reinterpret_cast<const float4*>(row_ptr);

    // 1. Vectorized & scalar max finding
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = vec_ptr[i];
        if (v.x > local_max) local_max = v.x;
        if (v.y > local_max) local_max = v.y;
        if (v.z > local_max) local_max = v.z;
        if (v.w > local_max) local_max = v.w;
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Intra-warp reduction for max using warp shuffles (no syncs)
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (threadIdx.x % warpSize == 0) {
        s_max[threadIdx.x / warpSize] = local_max;
    }
    __syncthreads();

    // Cross-warp reduction for max (single sync)
    T global_max = -1e30f;
    int num_warps = (blockDim.x + warpSize - 1) / warpSize;
    if (threadIdx.x == 0) {
        T val = s_max[0];
        for (int i = 1; i < num_warps; ++i) {
            val = max(val, s_max[i]);
        }
        global_max = val;
    }
    __syncthreads();
    global_max = __shfl_sync(0xFFFFFFFF, global_max, 0);

    // 2. Vectorized & scalar exp computation + sum accumulation
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = vec_ptr[i];
        float4 e;
        e.x = expf(v.x - global_max);
        e.y = expf(v.y - global_max);
        e.z = expf(v.z - global_max);
        e.w = expf(v.w - global_max);
        s_exp[i] = make_float4(e.x, e.y, e.z, e.w);
        local_sum += e.x + e.y + e.z + e.w;
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        float e = expf(val - global_max);
        s_exp[i] = e;
        local_sum += e;
    }

    // Intra-warp reduction for sum using warp shuffles (no syncs)
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (threadIdx.x % warpSize == 0) {
        s_sum[threadIdx.x / warpSize] = local_sum;
    }
    __syncthreads();

    // Cross-warp reduction for sum (single sync)
    float global_sum = 0.0f;
    if (threadIdx.x == 0) {
        float val = s_sum[0];
        for (int i = 1; i < num_warps; ++i) {
            val += s_sum[i];
        }
        global_sum = val;
    }
    __syncthreads();
    global_sum = __shfl_sync(0xFFFFFFFF, global_sum, 0);

    // 3. Normalization using stored exponential values (no recomputation)
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 e = s_exp[i];
        float4 o;
        o.x = e.x / global_sum;
        o.y = e.y / global_sum;
        o.z = e.z / global_sum;
        o.w = e.w / global_sum;
        ((float4*)out_ptr)[i] = o;
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = s_exp[i] / global_sum;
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
    size_t shared_mem_size = 3 * block_size * sizeof(float);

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
