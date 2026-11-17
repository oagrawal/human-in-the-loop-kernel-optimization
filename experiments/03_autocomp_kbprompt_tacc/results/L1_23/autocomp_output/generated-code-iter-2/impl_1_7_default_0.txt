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

    extern __shared__ char shared_mem[];
    // Unified shared memory layout: s_max for reduction, s_exp for intermediate exp values
    T* s_max = reinterpret_cast<T*>(shared_mem);
    T* s_exp = s_max + blockDim.x;

    T local_max = -INFINITY;

    // Pass 1: Find row maximum
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();

    // Parallel reduction for max
    #pragma unroll
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_max[threadIdx.x + stride] > s_max[threadIdx.x])
                s_max[threadIdx.x] = s_max[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_max = s_max[0];
    __syncthreads();

    // Pass 2: Compute exp(val - global_max), store in shared memory, and accumulate local sum
    T local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        T exp_val = expf(val - global_max);
        // Store exp value for reduction; optimized for dim <= blockDim.x
        if (i == threadIdx.x) {
            s_exp[threadIdx.x] = exp_val;
        }
        local_sum += exp_val;
    }
    __syncthreads();

    // Parallel reduction for sum
    #pragma unroll
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_exp[threadIdx.x] += s_exp[threadIdx.x + stride];
        }
        __syncthreads();
    }
    T global_sum = s_exp[0];
    __syncthreads();

    // Pass 3: Compute final softmax output using stored exp values
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (i == threadIdx.x) {
            out_ptr[i] = s_exp[threadIdx.x] / global_sum;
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
    with_cuda=True,
    verbose=True
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
