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

    // Optimization 3: Cache redundantly computed exp data in shared memory
    extern __shared__ float s_exp[];
    __shared__ float s_max[512];
    __shared__ float s_sum[512];

    T local_max = -INFINITY;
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
    s_max[threadIdx.x] = static_cast<float>(local_max);
    __syncthreads();

    // Parallel reduction for max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_max[threadIdx.x + stride] > s_max[threadIdx.x])
                s_max[threadIdx.x] = s_max[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_max = static_cast<T>(s_max[0]);
    __syncthreads();

    // 2. Cache redundantly computed exp data in shared memory (computed ONCE)
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = vec_ptr[i];
        s_exp[i*4]     = expf(v.x - global_max);
        s_exp[i*4 + 1] = expf(v.y - global_max);
        s_exp[i*4 + 2] = expf(v.z - global_max);
        s_exp[i*4 + 3] = expf(v.w - global_max);
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        s_exp[i] = expf(static_cast<float>(row_ptr[i]) - global_max);
    }
    __syncthreads();

    // 3. Reduce cached exp values for sum
    s_sum[threadIdx.x] = s_exp[threadIdx.x];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_sum = static_cast<T>(s_sum[0]);
    __syncthreads();

    // 4. Normalize using cached exp values (avoids recomputing exp)
    float4* out_vec_ptr = reinterpret_cast<float4*>(out_ptr);
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 o;
        o.x = s_exp[i*4]     / global_sum;
        o.y = s_exp[i*4 + 1] / global_sum;
        o.z = s_exp[i*4 + 2] / global_sum;
        o.w = s_exp[i*4 + 3] / global_sum;
        out_vec_ptr[i] = o;
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = static_cast<T>(s_exp[i] / global_sum);
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");

    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    
    // Fixed to a warp multiple for optimal occupancy on A100
    int block_size = 256; 
    int grid_size = batch_size;
    // Shared memory: dim * sizeof(float) for cached exp values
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
