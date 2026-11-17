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

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Find maximum value using vectorized loads and warp reduction
    int i = threadIdx.x * 4;
    while (i + 3 < dim) {
        float4 vec = *reinterpret_cast<const float4*>(row_ptr + i);
        local_max = fmaxf(local_max, vec.x);
        local_max = fmaxf(local_max, vec.y);
        local_max = fmaxf(local_max, vec.z);
        local_max = fmaxf(local_max, vec.w);
        i += blockDim.x * 4;
    }
    // Scalar tail
    for (; i < dim; ++i) {
        local_max = fmaxf(local_max, row_ptr[i]);
    }

    // Warp reduction for max (no __syncthreads needed)
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    float global_max = __shfl_sync(0xFFFFFFFF, local_max, 0);

    // Pass 2: Compute exp and sum
    local_sum = 0.0f;
    i = threadIdx.x * 4;
    while (i + 3 < dim) {
        float4 vec = *reinterpret_cast<const float4*>(row_ptr + i);
        float e0 = expf(vec.x - global_max);
        float e1 = expf(vec.y - global_max);
        float e2 = expf(vec.z - global_max);
        float e3 = expf(vec.w - global_max);
        local_sum += e0 + e1 + e2 + e3;
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
        local_sum += expf(row_ptr[i] - global_max);
    }

    // Warp reduction for sum
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    float global_sum = __shfl_sync(0xFFFFFFFF, local_sum, 0);

    // Pass 3: Write output (recompute exp to avoid shared memory)
    i = threadIdx.x * 4;
    float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
    while (i + 3 < dim) {
        float4 vec = *reinterpret_cast<const float4*>(row_ptr + i);
        float4 out_vec;
        out_vec.x = expf(vec.x - global_max) / global_sum;
        out_vec.y = expf(vec.y - global_max) / global_sum;
        out_vec.z = expf(vec.z - global_max) / global_sum;
        out_vec.w = expf(vec.w - global_max) / global_sum;
        *out_ptr_f4 = out_vec;
        out_ptr_f4++;
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
        out_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");
    TORCH_CHECK(out.is_cuda(), "Output must be a CUDA tensor");
    TORCH_CHECK(out.is_contiguous(), "Output must be contiguous");
    TORCH_CHECK(x.sizes() == out.sizes(), "Input and output shapes must match");

    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 32; // One warp per row eliminates inter-warp syncs
    
    // Launch one block per row
    int grid_size = batch_size;
    
    softmax_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out);"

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
        self.out_buf = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.out_buf is None or self.out_buf.shape != x.shape:
            self.out_buf = torch.empty_like(x)
        return module.softmax_cuda(x, self.out_buf)
