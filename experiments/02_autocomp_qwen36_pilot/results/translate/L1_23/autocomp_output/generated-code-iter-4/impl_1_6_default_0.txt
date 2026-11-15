import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    int warpSize = 32;
    int warpId = tid / warpSize;
    int laneId = tid % warpSize;

    // Shared memory for warp-level reduction results
    extern __shared__ float sdata[];
    float* s_max = sdata;
    float* s_sum = sdata + (blockSize / warpSize);

    // Pass 1: Find row-wise maximum using warp-level reduction
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, input[row * D + i]);
    }

    // Warp-level reduction for max
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }

    // Store warp max to shared memory and sync
    if (laneId == 0) {
        s_max[warpId] = local_max;
    }
    __syncthreads();

    // Final reduction across warps for row max
    if (tid == 0) {
        float warp_max = s_max[0];
        #pragma unroll
        for (int i = 1; i < blockSize / warpSize; i++) {
            warp_max = fmaxf(warp_max, s_max[i]);
        }
        s_max[0] = warp_max;
    }
    __syncthreads();
    float row_max = s_max[0];

    // Pass 2: Compute exp and accumulate sum using warp-level reduction
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float e = expf(input[row * D + i] - row_max);
        local_sum += e;
    }

    // Warp-level reduction for sum
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }

    // Store warp sum to shared memory and sync
    if (laneId == 0) {
        s_sum[warpId] = local_sum;
    }
    __syncthreads();

    // Final reduction across warps for row sum
    if (tid == 0) {
        float warp_sum = s_sum[0];
        #pragma unroll
        for (int i = 1; i < blockSize / warpSize; i++) {
            warp_sum += s_sum[i];
        }
        s_sum[0] = warp_sum;
    }
    __syncthreads();
    float row_sum = s_sum[0];

    // Pass 3: Normalize
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        output[row * D + i] = expf(input[row * D + i] - row_max) / row_sum;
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
    int gridSize = N;
    // Shared memory: max and sum for each warp (blockSize / warpSize entries each)
    size_t sharedMemSize = (2 * (blockSize / 32)) * sizeof(float);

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
    m.def("softmax_cuda", &softmax_cuda, "Softmax along dim 1");
}
"""

my_module = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '-arch=sm_80', '--use_fast_math'],
    extra_cflags=['-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return my_module.softmax_cuda(x)
