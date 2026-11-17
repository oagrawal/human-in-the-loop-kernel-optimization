import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const T* row_ptr = x + row * dim;
    T* out_ptr = out + row * dim;

    // Shared memory: max, sum, and exp values
    extern __shared__ char shared_mem[];
    T* s_max = reinterpret_cast<T*>(shared_mem);
    T* s_sum = s_max + blockDim.x;
    T* s_exp = s_sum + blockDim.x;

    T local_max = -INFINITY;
    
    // Vectorization setup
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
    s_max[threadIdx.x] = local_max;
    __syncthreads();

    // Parallel reduction for max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_max[threadIdx.x + stride] > s_max[threadIdx.x])
                s_max[threadIdx.x] = s_max[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_max = s_max[0];
    __syncthreads();

    // 2. Vectorized & scalar exp computation + sum accumulation
    // Reuse intermediate results: store exp in shared memory
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 v = vec_ptr[i];
        float4 e;
        e.x = expf(v.x - global_max);
        e.y = expf(v.y - global_max);
        e.z = expf(v.z - global_max);
        e.w = expf(v.w - global_max);
        int idx = i * 4;
        s_exp[idx + 0] = e.x;
        s_exp[idx + 1] = e.y;
        s_exp[idx + 2] = e.z;
        s_exp[idx + 3] = e.w;
        local_sum += e.x + e.y + e.z + e.w;
    }
    for (int i = vec_dim * 4 + threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        float e = expf(val - global_max);
        s_exp[i] = e;
        local_sum += e;
    }
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();

    // Parallel reduction for sum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_sum = s_sum[0];
    __syncthreads();

    // 3. Normalization using stored exp values (avoids recomputation)
    float4* out_vec_ptr = reinterpret_cast<float4*>(out_ptr);
    for (int i = threadIdx.x; i < vec_dim; i += blockDim.x) {
        float4 o;
        int idx = i * 4;
        o.x = s_exp[idx + 0] / global_sum;
        o.y = s_exp[idx + 1] / global_sum;
        o.z = s_exp[idx + 2] / global_sum;
        o.w = s_exp[idx + 3] / global_sum;
        out_vec_ptr[i] = o;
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
    
    // Optimal block size: multiple of 32, good occupancy on A100
    int block_size = 256;
    if (dim < block_size) {
        block_size = 128;
        while (block_size > dim) block_size /= 2;
    }
    int grid_size = batch_size;
    
    // Shared memory: max, sum, and exp values for the entire dimension
    size_t shared_mem_size = (2 * block_size + dim) * sizeof(float);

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
