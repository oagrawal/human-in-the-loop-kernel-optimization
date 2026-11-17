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

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    float local_max = -1e30f;
    float local_sum = 0.0f;

    // Grid-stride loop to compute local max
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }
    
    // Warp-level reduction for max using shuffle primitives
    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffff, local_max, mask));
    }
    
    __shared__ float s_max[32];
    int warp_id = threadIdx.x / warpSize;
    s_max[warp_id] = local_max;
    __syncthreads();
    
    // Merge warp results to get block max
    float block_max = s_max[0];
    if (warp_id == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 1; i < num_warps; i++) {
            block_max = max(block_max, s_max[i]);
        }
    }
    block_max = __shfl_sync(0xffffffff, block_max, 0);
    __syncthreads();

    // Grid-stride loop to compute exp and local sum
    local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_sum += expf(row_ptr[i] - block_max);
    }
    
    // Warp-level reduction for sum using shuffle primitives
    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, mask);
    }
    
    __shared__ float s_sum[32];
    s_sum[warp_id] = local_sum;
    __syncthreads();
    
    // Merge warp results to get block sum
    float block_sum = s_sum[0];
    if (warp_id == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 1; i < num_warps; i++) {
            block_sum += s_sum[i];
        }
    }
    block_sum = __shfl_sync(0xffffffff, block_sum, 0);
    __syncthreads();

    // Normalize output
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = expf(row_ptr[i] - block_max) / block_sum;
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
    // Align block size to warp size for optimal warp-level primitive usage
    block_size = (block_size + 31) / 32 * 32;
    int grid_size = batch_size;
    size_t shared_mem_size = 64 * sizeof(float);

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
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80'],
    extra_cflags=[''],
    with_cuda=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
