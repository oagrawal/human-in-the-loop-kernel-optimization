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
    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Add padding to avoid bank conflicts during reduction
    extern __shared__ float sdata[];

    // Pass 1: Find row-wise maximum
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, input[row * D + i]);
    }
    sdata[tid + 1] = local_max;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid + 1] = fmaxf(sdata[tid + 1], sdata[tid + s + 1]);
        __syncthreads();
    }
    float row_max = sdata[1];

    // Pass 2: Compute exp and accumulate sum
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float val = expf(input[row * D + i] - row_max);
        local_sum += val;
    }
    sdata[tid + 1] = local_sum;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid + 1] += sdata[tid + s + 1];
        __syncthreads();
    }
    float row_sum = sdata[1];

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
    // Allocate extra element for padding to avoid bank conflicts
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
