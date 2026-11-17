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

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;

    extern __shared__ char shared_mem[];
    T* s_warp_max = reinterpret_cast<T*>(shared_mem);
    T* s_warp_sum = s_warp_max + num_warps;

    // Pass 1: Find max
    T local_max = -INFINITY;
    for (int i = tid; i < dim; i += blockDim.x) {
        local_max = max(local_max, row_ptr[i]);
    }

    // Warp-level reduction for max
    T warp_max = local_max;
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
    }

    if (lane_id == 0) {
        s_warp_max[warp_id] = warp_max;
    }
    __syncthreads();

    T global_max = -INFINITY;
    if (tid == 0) {
        for (int i = 0; i < num_warps; ++i) {
            global_max = max(global_max, s_warp_max[i]);
        }
        s_warp_max[0] = global_max;
    }
    __syncthreads();
    global_max = s_warp_max[0];

    // Pass 2: Compute exp and sum
    T local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        T exp_val = expf(val - global_max);
        local_sum += exp_val;
        out_ptr[i] = exp_val;
    }

    // Warp-level reduction for sum
    T warp_sum = local_sum;
    for (int offset = 16; offset > 0; offset >>= 1) {
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
    }

    if (lane_id == 0) {
        s_warp_sum[warp_id] = warp_sum;
    }
    __syncthreads();

    T global_sum = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < num_warps; ++i) {
            global_sum += s_warp_sum[i];
        }
        s_warp_sum[0] = global_sum;
    }
    __syncthreads();
    global_sum = s_warp_sum[0];

    // Normalize
    for (int i = tid; i < dim; i += blockDim.x) {
        out_ptr[i] /= global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");

    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    
    int block_size = (dim < 512) ? dim : 512;
    block_size = (block_size + 31) / 32 * 32; // Round up to multiple of 32
    block_size = max(block_size, 32); // Ensure at least 32 threads
    int grid_size = batch_size;
    size_t shared_mem_size = 2 * (block_size / 32) * sizeof(float);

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
