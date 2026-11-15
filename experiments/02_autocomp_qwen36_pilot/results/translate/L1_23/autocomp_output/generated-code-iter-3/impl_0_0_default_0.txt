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
    
    // Shared memory for reduction operations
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
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        __syncthreads();
    }
    float row_max = s_max[0];

    // Pass 2: Compute exp and accumulate sum
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = tid; i < D; i += blockSize) {
        float e = expf(input[row * D + i] - row_max);
        local_sum += e;
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float row_sum = s_sum[0];

    // Pass 3: Normalize
    // Recomputing exp here avoids shared memory bounds issues for arbitrary D sizes
    // while maintaining high throughput via fast math and coalesced access.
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
