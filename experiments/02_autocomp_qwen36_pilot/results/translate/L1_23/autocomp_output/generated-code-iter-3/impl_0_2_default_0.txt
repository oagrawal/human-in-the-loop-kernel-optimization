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

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int blockSize = blockDim.x;

    // 1. Coalesced global-to-shared memory load
    // Consecutive threads access consecutive memory addresses, maximizing memory throughput.
    for (int i = tid; i < D; i += blockSize) {
        sdata[i] = input[row * D + i];
    }
    __syncthreads();

    // 2. Warp-level reduction for row-wise maximum
    // Eliminates intermediate __syncthreads() and shared memory bank conflicts
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, sdata[i]);
    }
    #pragma unroll
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    float row_max = __shfl_sync(0xffffffff, local_max, 0);

    // 3. Warp-level reduction for sum of exponentials
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float val = expf(sdata[i] - row_max);
        local_sum += val;
    }
    #pragma unroll
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }
    float row_sum = __shfl_sync(0xffffffff, local_sum, 0);

    // 4. Normalize and write output
    // Directly computes final values using cached shared memory data
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        output[row * D + i] = expf(sdata[i] - row_max) / row_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");

    int N = input.size(0);
    int D = input.size(1);

    auto output = torch::empty_like(input);

    // 32 threads per block perfectly aligns with a single warp, enabling pure warp-shuffle reductions
    int blockSize = 32;
    int gridSize = N;
    // Dynamically allocate shared memory to safely handle arbitrary D without bank conflicts or OOB access
    size_t sharedMemSize = (D > blockSize ? D : blockSize) * sizeof(float);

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
