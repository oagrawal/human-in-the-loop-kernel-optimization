import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <algorithm>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    // Grid-stride loop over the batch dimension to reduce launch overhead
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    
    // Shared memory allocation (per block, reused across rows)
    extern __shared__ char shared_mem[];
    float* s_partial = reinterpret_cast<float*>(shared_mem);
    float* s_exp = s_partial + (blockDim.x / 32); // Sufficient space for warp partials

    for (; row < batch_size; row += stride) {
        const float* row_ptr = x + row * dim;
        float* out_ptr = out + row * dim;

        int block_size = blockDim.x;
        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        int warps_per_block = block_size / 32;

        // Pass 1: Find maximum value in the row (vectorized)
        float local_max = -INFINITY;
        int i = threadIdx.x * 4;
        const float4* row_ptr_f4 = reinterpret_cast<const float4*>(row_ptr);
        float4 vec;
        
        while (i + 3 < dim) {
            vec = row_ptr_f4[i/4];
            if (vec.x > local_max) local_max = vec.x;
            if (vec.y > local_max) local_max = vec.y;
            if (vec.z > local_max) local_max = vec.z;
            if (vec.w > local_max) local_max = vec.w;
            i += block_size * 4;
        }
        for (; i < dim; ++i) {
            if (row_ptr[i] > local_max) local_max = row_ptr[i];
        }

        // Warp-level reduction for max
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
        }
        if (lane_id == 0) s_partial[warp_id] = local_max;
        __syncthreads();

        // Inter-warp reduction for max
        float warp_max = (lane_id < warps_per_block) ? s_partial[lane_id] : -INFINITY;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_max = max(warp_max, __shfl_down_sync(0xFFFFFFFF, warp_max, offset));
        }
        if (lane_id == 0) s_partial[0] = warp_max;
        __syncthreads();

        float global_max = s_partial[0];

        // Pass 2: Compute exp and sum
        float local_sum = 0.0f;
        i = threadIdx.x * 4;
        while (i + 3 < dim) {
            vec = row_ptr_f4[i/4];
            float e0 = expf(vec.x - global_max);
            float e1 = expf(vec.y - global_max);
            float e2 = expf(vec.z - global_max);
            float e3 = expf(vec.w - global_max);

            // Store exp values in shared memory for reuse
            s_exp[threadIdx.x * 4 + 0] = e0;
            s_exp[threadIdx.x * 4 + 1] = e1;
            s_exp[threadIdx.x * 4 + 2] = e2;
            s_exp[threadIdx.x * 4 + 3] = e3;

            local_sum += e0 + e1 + e2 + e3;
            i += block_size * 4;
        }
        for (; i < dim; ++i) {
            local_sum += expf(row_ptr[i] - global_max);
        }

        // Warp-level reduction for sum
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        }
        if (lane_id == 0) s_partial[warp_id] = local_sum;
        __syncthreads();

        // Inter-warp reduction for sum
        float warp_sum = (lane_id < warps_per_block) ? s_partial[lane_id] : 0.0f;
        for (int offset = warps_per_block / 2; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, offset);
        }
        if (lane_id == 0) s_partial[0] = warp_sum;
        __syncthreads();

        float global_sum = s_partial[0];

        // Pass 3: Compute final softmax output
        i = threadIdx.x * 4;
        float4* out_ptr_f4 = reinterpret_cast<float4*>(out_ptr);
        while (i + 3 < dim) {
            float4 out_vec;
            out_vec.x = s_exp[threadIdx.x * 4 + 0] / global_sum;
            out_vec.y = s_exp[threadIdx.x * 4 + 1] / global_sum;
            out_vec.z = s_exp[threadIdx.x * 4 + 2] / global_sum;
            out_vec.w = s_exp[threadIdx.x * 4 + 3] / global_sum;
            out_ptr_f4[i/4] = out_vec;
            i += block_size * 4;
        }
        for (; i < dim; ++i) {
            out_ptr[i] = expf(row_ptr[i] - global_max) / global_sum;
        }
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
    int block_size = 256;
    
    // Fixed small grid size to drastically reduce launch overhead.
    // The kernel uses a grid-stride loop to cover all batch rows.
    int grid_size = std::min(32, (batch_size + block_size - 1) / block_size);
    
    // Shared memory: warps_per_block floats for partial results + blockDim.x*4 floats for exp values
    size_t shared_mem_size = (block_size / 32 + block_size * 4) * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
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
