import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>

template <typename T>
__device__ T warpReduceMax(T val) {
    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        val = max(val, __shfl_down_sync(0xffffffff, val, mask));
    }
    return val;
}

template <typename T>
__device__ T warpReduceSum(T val) {
    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, mask);
    }
    return val;
}

template <typename T>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    int grid_stride = gridDim.x;

    // Grid-stride loop: each block processes multiple rows
    for (int b = row; b < batch_size; b += grid_stride) {
        const T* row_ptr = x + b * dim;
        T* out_ptr = out + b * dim;

        extern __shared__ char shared_mem[];
        T* s_max = reinterpret_cast<T*>(shared_mem);
        T* s_exp_sum = s_max + blockDim.x;

        T local_max = -CUDART_INF_F;
        T local_sum = 0.0f;

        // Pass 1: Find maximum value in the row
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            local_max = max(local_max, row_ptr[i]);
        }
        // Warp-level reduction for max
        local_max = warpReduceMax(local_max);
        s_max[threadIdx.x] = local_max;
        __syncthreads();

        // Block-wide reduction for max
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                if (s_max[threadIdx.x + stride] > s_max[threadIdx.x])
                    s_max[threadIdx.x] = s_max[threadIdx.x + stride];
            }
            __syncthreads();
        }
        T global_max = s_max[0];
        __syncthreads();

        // Pass 2: Compute exp(val - global_max) and reduce sum
        local_sum = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            local_sum += expf(row_ptr[i] - global_max);
        }
        // Warp-level reduction for sum
        local_sum = warpReduceSum(local_sum);
        s_exp_sum[threadIdx.x] = local_sum;
        __syncthreads();

        // Block-wide reduction for sum
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                s_exp_sum[threadIdx.x] += s_exp_sum[threadIdx.x + stride];
            }
            __syncthreads();
        }
        T global_sum = s_exp_sum[0];
        __syncthreads();

        // Pass 3: Compute final softmax output
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            out_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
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

    // Optimized launch configuration
    int block_size = 256;
    int grid_size = (batch_size < 1024) ? batch_size : 1024;
    size_t shared_mem_size = 2 * block_size * sizeof(float);

    softmax_kernel<float><<<grid_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x);"

module = load_inline(
    name='softmax_custom_opt',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80'],
    extra_cflags=[''],
    with_cuda=True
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
        return module.softmax_cuda(x)
