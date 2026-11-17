import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <typename scalar_t>
__device__ __forceinline__ scalar_t warpReduceMax(scalar_t val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val = max(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t warpReduceSum(scalar_t val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

template <typename scalar_t>
__global__ void softmax_kernel(const scalar_t* __restrict__ input,
                               scalar_t* __restrict__ output,
                               int batch_size,
                               int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const scalar_t* in_row = input + (int64_t)row * dim;
    scalar_t* out_row = output + (int64_t)row * dim;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int stride = (dim + num_threads - 1) / num_threads;

    // Pass 1: Compute local max
    scalar_t local_max = -1e20;
    for (int i = tid; i < dim; i += stride) {
        local_max = max(local_max, in_row[i]);
    }
    local_max = warpReduceMax(local_max);

    __shared__ scalar_t s_max;
    if (tid == 0) s_max = local_max;
    __syncthreads();
    scalar_t row_max = s_max;

    // Pass 2: Compute local sum of exp(x - max)
    scalar_t local_sum = 0.0;
    for (int i = tid; i < dim; i += stride) {
        scalar_t exp_val = exp(in_row[i] - row_max);
        local_sum += exp_val;
    }
    local_sum = warpReduceSum(local_sum);

    __shared__ scalar_t s_sum;
    if (tid == 0) s_sum = local_sum;
    __syncthreads();
    scalar_t row_sum = s_sum;

    // Pass 3: Normalize
    for (int i = tid; i < dim; i += stride) {
        out_row[i] = exp(in_row[i] - row_max) / (row_sum + 1e-12);
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);
    int batch_size = input_contig.size(0);
    int dim = input_contig.size(1);
    int block = 256;
    int grid = batch_size;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(input_contig.scalar_type(), "softmax_cuda", ([&] {
        softmax_kernel<scalar_t><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            input_contig.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            batch_size,
            dim
        );
    }));
    return output;
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Compile the custom CUDA kernel inline with A100-specific optimizations
custom_ops = load_inline(
    name='custom_softmax',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '--use_fast_math', '-arch=sm_80']
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom optimized CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using inline CUDA C++.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return custom_ops.softmax_cuda(x)
