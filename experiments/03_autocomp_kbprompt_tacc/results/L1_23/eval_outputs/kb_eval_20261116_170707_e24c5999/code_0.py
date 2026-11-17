import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* __restrict__ input,
                               float* __restrict__ output,
                               int batch_size,
                               int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* in_row = input + row * dim;
    float* out_row = output + row * dim;

    extern __shared__ char s_mem[];
    float* s_max = (float*)s_mem;
    float* s_sum = (float*)(s_max + blockDim.x);

    // Pass 1: Compute local maximum
    float local_max = -1e38f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        local_max = fmaxf(local_max, in_row[i]);
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();

    // Parallel reduction for max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float row_max = s_max[0];

    // Pass 2: Compute exp and local sum
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float val = expf(in_row[i] - row_max);
        out_row[i] = val;
        local_sum += val;
    }
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();

    // Parallel reduction for sum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float row_sum = s_sum[0];

    // Pass 3: Normalize
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_row[i] = out_row[i] / row_sum;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor softmax_forward(torch::Tensor input) {
    if (!input.is_contiguous()) {
        input = input.contiguous();
    }
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int dim = input.size(1);

    int block_size = 256;
    int grid_size = batch_size;
    size_t shared_mem_size = (block_size * 2) * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim);
    return output;
}
"""

softmax_ext = load_inline(
    name='optimized_softmax_ext',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_forward'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_ext.softmax_forward(x)
