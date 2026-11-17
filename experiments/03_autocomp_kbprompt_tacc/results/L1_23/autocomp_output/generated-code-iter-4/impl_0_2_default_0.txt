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

    // 1. Find local max using grid-stride loop
    T local_max = -INFINITY;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // 2. Warp-level reduction for max using __shfl_down_sync
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    extern __shared__ char shared_mem[];
    T* s_max = reinterpret_cast<T*>(shared_mem);
    T* s_sum = s_max + blockDim.x;

    // 3. Cross-warp reduction for max
    if (threadIdx.x % warpSize == 0) {
        s_max[threadIdx.x / warpSize] = local_max;
    }
    __syncthreads();

    T global_max = -INFINITY;
    int num_warps = blockDim.x / warpSize;
    int mask = (1 << num_warps) - 1;
    if (threadIdx.x < num_warps) {
        global_max = s_max[threadIdx.x];
    }
    for (int offset = num_warps / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < num_warps) {
            global_max = max(global_max, __shfl_down_sync(mask, global_max, offset));
        }
    }
    global_max = __shfl_sync(mask, global_max, 0);

    // Broadcast global_max
    if (threadIdx.x == 0) s_max[0] = global_max;
    __syncthreads();
    global_max = s_max[0];

    // 4. Compute exp and local sum
    T local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        T val = row_ptr[i];
        local_sum += expf(val - global_max);
    }

    // 5. Warp-level reduction for sum using __shfl_down_sync
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // 6. Cross-warp reduction for sum
    if (threadIdx.x % warpSize == 0) {
        s_sum[threadIdx.x / warpSize] = local_sum;
    }
    __syncthreads();

    T global_sum = 0.0f;
    if (threadIdx.x < num_warps) {
        global_sum = s_sum[threadIdx.x];
    }
    for (int offset = num_warps / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < num_warps) {
            global_sum += __shfl_down_sync(mask, global_sum, offset);
        }
    }
    global_sum = __shfl_sync(mask, global_sum, 0);

    // Broadcast global_sum
    if (threadIdx.x == 0) s_sum[0] = global_sum;
    __syncthreads();
    global_sum = s_sum[0];

    // 7. Normalize
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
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
    with_cuda=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
