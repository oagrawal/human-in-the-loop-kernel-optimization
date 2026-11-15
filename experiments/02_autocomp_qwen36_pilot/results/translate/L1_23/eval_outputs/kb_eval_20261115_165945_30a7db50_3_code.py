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
    // Shared memory layout:
    // [0 .. blockSize-1]       : row-wise maximum
    // [blockSize .. 2*blockSize-1] : cached exp values (optimization #4)
    // [2*blockSize .. 3*blockSize-1] : reduction sum
    extern __shared__ float sdata[]; 

    // Pass 1: Find row-wise maximum
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, input[row * D + i]);
    }
    sdata[tid] = local_max;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    float row_max = sdata[0];

    // Pass 2: Compute exp, cache in shared memory, accumulate sum
    // Optimization #4 Applied: Cache exp values to avoid recomputation & redundant global reads in Pass 3
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float val = expf(input[row * D + i] - row_max);
        sdata[blockSize + tid] = val; // Store once per thread in shared memory
        local_sum += val;
    }
    __syncthreads();

    sdata[2 * blockSize + tid] = local_sum;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[2 * blockSize + tid] += sdata[2 * blockSize + tid + s];
        __syncthreads();
    }
    float row_sum = sdata[2 * blockSize];

    // Pass 3: Normalize using cached shared memory values (eliminates second global read)
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        output[row * D + i] = sdata[blockSize + tid] / row_sum;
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
    size_t sharedMemSize = 3 * blockSize * sizeof(float);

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
        # Ensure contiguous layout to maximize memory coalescing
        if not x.is_contiguous():
            x = x.contiguous()
        return my_module.softmax_cuda(x)
