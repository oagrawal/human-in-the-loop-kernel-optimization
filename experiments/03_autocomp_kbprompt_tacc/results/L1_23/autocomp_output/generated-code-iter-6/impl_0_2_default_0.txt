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

    // Block size is 32 (one warp), so no shared memory or inter-warp syncs needed.
    int lane_id = threadIdx.x;
    int block_size = 32;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Find maximum value in the row (vectorized)
    const float4* row_ptr_f4 = reinterpret_cast<const float4*>(row_ptr);
    int i = lane_id * 4;
    float4 vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        if (vec.x > local_max) local_max = vec.x;
        if (vec.y > local_max) local_max = vec.y;
        if (vec.z > local_max) local_max = vec.z;
        if (vec.w > local_max) local_max = vec.w;
        i += block_size * 4;
    }
    // Handle remainder
    for (; i < dim; i += block_size) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level reduction for max using shuffle (no syncs needed)
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // local_max now holds the global max for the row.
    float global_max = local_max;

    // Pass 2: Compute exp(val - global_max) and reduce sum (vectorized)
    local_sum = 0.0f;
    i = lane_id * 4;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        local_sum += expf(vec.x - global_max);
        local_sum += expf(vec.y - global_max);
        local_sum += expf(vec.z - global_max);
        local_sum += expf(vec.w - global_max);
        i += block_size * 4;
    }
    // Handle remainder
    for (; i < dim; i += block_size) {
        float val = row_ptr[i];
        local_sum += expf(val - global_max);
    }

    // Warp-level reduction for sum using shuffle (no syncs needed)
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // local_sum now holds the global sum for the row.
    float global_sum = local_sum;

    // Pass 3: Compute final softmax output (vectorized)
    float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
    i = lane_id * 4;
    float4 out_vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        out_vec.x = expf(vec.x - global_max) / global_sum;
        out_vec.y = expf(vec.y - global_max) / global_sum;
        out_vec.z = expf(vec.z - global_max) / global_sum;
        out_vec.w = expf(vec.w - global_max) / global_sum;
        out_ptr_f4[i/4] = out_vec;
        i += block_size * 4;
    }
    // Handle remainder
    for (; i < dim; i += block_size) {
        float val = row_ptr[i];
        out_ptr[i] = expf(val - global_max) / global_sum;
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
    int block_size = 32;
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
