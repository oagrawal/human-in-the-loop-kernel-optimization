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

    extern __shared__ char shared_mem[];
    float* s_partial = reinterpret_cast<float*>(shared_mem);

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;

    // Pass 1: Find maximum value (coalesced float4 loads)
    float local_max = -INFINITY;
    int i = threadIdx.x * 4;
    const float4* row_ptr_f4 = reinterpret_cast<const float4*>(row_ptr);
    float4 vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        if (vec.x > local_max) local_max = vec.x;
        if (vec.y > local_max) local_max = vec.y;
        if (vec.z > local_max) local_max = vec.z;
        if (vec.w > local_max) local_max = vec.w;
        i += blockDim.x * 4;
    }
    // Fixed remainder loop for correct and coalesced access
    for (; i < dim; ++i) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }

    // Warp-level max reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // Inter-warp max reduction
    if (lane_id == 0) s_partial[warp_id] = local_max;
    __syncthreads();

    float global_max = -INFINITY;
    if (warp_id == 0) {
        float warp_max = (lane_id < warps_per_block) ? s_partial[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) s_partial[0] = warp_max;
    }
    __syncthreads();
    global_max = s_partial[0];

    // Pass 2: Compute exp, reduce sum, and store intermediate results
    float local_sum = 0.0f;
    i = threadIdx.x * 4;
    float4 out_vec;
    while (i < dim) {
        vec = row_ptr_f4[i/4];
        out_vec.x = expf(vec.x - global_max);
        out_vec.y = expf(vec.y - global_max);
        out_vec.z = expf(vec.z - global_max);
        out_vec.w = expf(vec.w - global_max);
        local_sum += out_vec.x + out_vec.y + out_vec.z + out_vec.w;
        reinterpret_cast<float4*>(out_ptr)[i/4] = out_vec;
        i += blockDim.x * 4;
    }
    // Fixed remainder loop
    for (; i < dim; ++i) {
        float val = expf(row_ptr[i] - global_max);
        local_sum += val;
        out_ptr[i] = val;
    }

    // Warp-level sum reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // Inter-warp sum reduction
    if (lane_id == 0) s_partial[warp_id] = local_sum;
    __syncthreads();

    float global_sum = 0.0f;
    if (warp_id == 0) {
        float warp_sum = (lane_id < warps_per_block) ? s_partial[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) s_partial[0] = warp_sum;
    }
    __syncthreads();
    global_sum = s_partial[0];

    // Numerical stability check to prevent division by zero
    if (global_sum == 0.0f || isnan(global_sum)) global_sum = 1.0f;

    // Pass 3: Normalize output (single pass over stored intermediates)
    i = threadIdx.x * 4;
    while (i < dim) {
        out_vec = reinterpret_cast<float4*>(out_ptr)[i/4];
        out_vec.x /= global_sum;
        out_vec.y /= global_sum;
        out_vec.z /= global_sum;
        out_vec.w /= global_sum;
        reinterpret_cast<float4*>(out_ptr)[i/4] = out_vec;
        i += blockDim.x * 4;
    }
    for (; i < dim; ++i) {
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
    int block_size = 256;
    int grid_size = batch_size;
    size_t shared_mem_size = block_size * sizeof(float);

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
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    extra_cflags=[''],
    with_cuda=True
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return module.softmax_cuda(x)
