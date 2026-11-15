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

    const float* row_ptr = input + row * D;
    float* out_ptr = output + row * D;

    int tid = threadIdx.x;
    int blockSize = blockDim.x;

    // Shared memory to cache exp values and avoid redundant computation
    extern __shared__ float sdata[];

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Load values and find row-wise maximum using warp shuffle reduction
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }
    // Warp-level reduction for max (blocks >= 32 threads)
    #pragma unroll
    for (int mask = blockSize >> 1; mask >= 32; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, mask));
    }
    // Broadcast max within warp
    local_max = __shfl_sync(0xffffffff, local_max, 0);

    // Pass 2: Compute exp, store in shared memory, and accumulate sum
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float exp_val = expf(row_ptr[i] - local_max);
        if (i < blockSize) {
            sdata[tid] = exp_val; // Cache to avoid recomputation in Pass 3
        }
        local_sum += exp_val;
    }
    // Warp-level reduction for sum
    #pragma unroll
    for (int mask = blockSize >> 1; mask >= 32; mask >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, mask);
    }
    // Broadcast sum within warp
    local_sum = __shfl_sync(0xffffffff, local_sum, 0);

    // Pass 3: Normalize using cached or recomputed exp values
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float exp_val;
        if (i < blockSize) {
            exp_val = sdata[tid];
        } else {
            exp_val = expf(row_ptr[i] - local_max);
        }
        out_ptr[i] = exp_val / local_sum;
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
    size_t sharedMemSize = blockSize * sizeof(float);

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
    extra_cuda_cflags=['-O3', '--gpu-architecture=sm_80'],
    extra_cflags=['-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return my_module.softmax_cuda(x)
