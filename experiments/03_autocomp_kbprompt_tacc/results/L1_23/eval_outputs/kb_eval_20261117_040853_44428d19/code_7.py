import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* in = x + row * dim;
    float* out_ptr = out + row * dim;

    // Dynamically sized shared memory: 
    // s_data: stores input row (dim floats)
    // s_exp:  stores exp values (dim floats)
    // s_tmp:  temporary buffer for warp/block reductions (block_size floats)
    extern __shared__ float s_mem[];
    float* s_data = s_mem;
    float* s_exp = s_data + dim;
    float* s_tmp = s_exp + dim;

    // 1. Load entire row into shared memory (Single global memory read per element)
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        s_data[i] = in[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // 2. Pass 1: Find maximum value
    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (s_data[i] > local_max) local_max = s_data[i];
    }
    // Warp-level reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (lane_id == 0) s_tmp[warp_id] = local_max;
    __syncthreads();

    // Inter-warp reduction for max
    float block_max = -FLT_MAX;
    for (int i = threadIdx.x; i < blockDim.x; i += 32) {
        block_max = max(block_max, s_tmp[i]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        block_max = max(block_max, __shfl_down_sync(0xFFFFFFFF, block_max, offset));
    }
    float global_max = __shfl_sync(0xFFFFFFFF, block_max, 0);

    // 3. Pass 2: Compute exp and sum
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float e = expf(s_data[i] - global_max);
        s_exp[i] = e; // Cache exp values to avoid recomputation
        local_sum += e;
    }
    __syncthreads();

    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (lane_id == 0) s_tmp[warp_id] = local_sum;
    __syncthreads();

    // Inter-warp reduction for sum
    float block_sum = 0.0f;
    for (int i = threadIdx.x; i < blockDim.x; i += 32) {
        block_sum += s_tmp[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        block_sum += __shfl_down_sync(0xFFFFFFFF, block_sum, offset);
    }
    float global_sum = __shfl_sync(0xFFFFFFFF, block_sum, 0);

    // 4. Pass 3: Compute final softmax output
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_ptr[i] = s_exp[i] / global_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "Input must be a contiguous CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");
    TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "Output must be a contiguous CUDA tensor");
    TORCH_CHECK(x.sizes() == out.sizes(), "Input and output shapes must match");

    int batch_size = x.size(0);
    int dim = x.size(1);
    int block_size = 256;
    
    // Shared memory: dim for input data + dim for cached exp values + block_size for temp reductions
    size_t shared_mem_size = (dim * 2 + block_size) * sizeof(float);

    softmax_kernel<<<batch_size, block_size, shared_mem_size>>>(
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
