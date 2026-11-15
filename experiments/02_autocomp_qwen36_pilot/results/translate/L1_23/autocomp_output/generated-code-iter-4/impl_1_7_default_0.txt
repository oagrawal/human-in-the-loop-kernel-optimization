import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Warp-level max reduction using shuffle instructions (0 syncs)
__device__ float warpReduceMax(float val) {
    constexpr int warpSize = 32;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp-level sum reduction using shuffle instructions (0 syncs)
__device__ float warpReduceSum(float val) {
    constexpr int warpSize = 32;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    constexpr int warpSize = 32;
    int warpId = tid / warpSize;
    int laneId = tid % warpSize;

    extern __shared__ float sdata[];
    float* s_max = sdata;
    float* s_sum = sdata + blockSize;

    // Pass 1: Find row-wise maximum
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, input[row * D + i]);
    }
    s_max[tid] = local_max;
    __syncthreads(); // 1. Sync after storing local max

    float warp_max = warpReduceMax(s_max[tid]);
    if (laneId == 0) {
        s_max[warpId] = warp_max;
    }
    __syncthreads(); // 2. Sync after storing warp max

    float row_max = (tid == 0) ? s_max[0] : -INFINITY;
    row_max = __shfl_sync(0xffffffff, row_max, 0); // Broadcast max within block (0 syncs)

    // Pass 2: Compute exp and accumulate sum
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_sum += expf(input[row * D + i] - row_max);
    }
    s_sum[tid] = local_sum;
    __syncthreads(); // 3. Sync after storing local sum

    float warp_sum = warpReduceSum(s_sum[tid]);
    if (laneId == 0) {
        s_sum[warpId] = warp_sum;
    }
    __syncthreads(); // 4. Sync after storing warp sum

    float row_sum = (tid == 0) ? s_sum[0] : 1.0f;
    row_sum = __shfl_sync(0xffffffff, row_sum, 0); // Broadcast sum within block (0 syncs)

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
    size_t sharedMemSize = 2 * blockSize * sizeof(float);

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
