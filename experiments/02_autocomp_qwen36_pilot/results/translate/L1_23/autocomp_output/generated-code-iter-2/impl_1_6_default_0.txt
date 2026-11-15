import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define ROWS_PER_BLOCK 4

__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D) {
    int blockIdx_row = blockIdx.x * ROWS_PER_BLOCK;
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    
    // Pad by 1 element to eliminate bank conflicts during power-of-two reduction steps
    extern __shared__ float sdata[];

    for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
        int row = blockIdx_row + r;
        if (row >= N) break;

        float row_max = -INFINITY;
        float row_sum = 0.0f;

        // Pass 1: Find row-wise maximum
        #pragma unroll
        for (int i = tid; i < D; i += blockSize) {
            row_max = fmaxf(row_max, input[row * D + i]);
        }
        sdata[tid] = row_max;
        __syncthreads();

        // Inter-warp reduction for max
        #pragma unroll
        for (int s = blockSize >> 1; s >= 32; s >>= 1) {
            if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
            __syncthreads();
        }
        // Intra-warp reduction for max (warp-synchronous, no __syncthreads needed)
        if (tid < 32) {
            volatile float* vsdata = sdata;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                vsdata[tid] = fmaxf(vsdata[tid], vsdata[tid + s]);
            }
        }
        float final_max = sdata[0];
        __syncthreads();

        // Pass 2: Compute exp and accumulate sum
        #pragma unroll
        for (int i = tid; i < D; i += blockSize) {
            float val = expf(input[row * D + i] - final_max);
            row_sum += val;
        }
        sdata[tid] = row_sum;
        __syncthreads();

        // Inter-warp reduction for sum
        #pragma unroll
        for (int s = blockSize >> 1; s >= 32; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
        // Intra-warp reduction for sum
        if (tid < 32) {
            volatile float* vsdata = sdata;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                vsdata[tid] += vsdata[tid + s];
            }
        }
        float final_sum = sdata[0];
        __syncthreads();

        // Pass 3: Normalize
        // Recomputing expf here is standard practice as it is computationally cheap compared to memory latency,
        // and avoids complex shared memory layout issues for arbitrary D.
        #pragma unroll
        for (int i = tid; i < D; i += blockSize) {
            output[row * D + i] = expf(input[row * D + i] - final_max) / final_sum;
        }
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");

    int N = input.size(0);
    int D = input.size(1);

    auto output = torch::empty_like(input);

    int blockSize = 256;
    int gridSize = (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    size_t sharedMemSize = (blockSize + 1) * sizeof(float);

    softmax_kernel<<<gridSize, blockSize, sharedMemSize>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, D
    );

    return output;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor softmax_cuda(torch::Tensor input);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_cuda", &softmax_cuda, "Optimized Softmax along dim 1");
}
"""

my_module = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--gpu-architecture=sm_80'],
    extra_cflags=['-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return my_module.softmax_cuda(x)
