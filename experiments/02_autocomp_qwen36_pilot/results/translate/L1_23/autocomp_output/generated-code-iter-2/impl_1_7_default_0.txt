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

    const float* in_row = input + row * D;
    float* out_row = output + row * D;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Shared memory only for inter-warp reduction (max 8 warps for 256 threads)
    extern __shared__ float sdata[];

    // Pass 1: Find row-wise maximum
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        local_max = fmaxf(local_max, in_row[i]);
    }

    // Warp-level reduction for max using shuffle primitives
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFF, local_max, offset);
        local_max = fmaxf(local_max, other);
    }
    float warp_max = __shfl_sync(0xFFFFFFFF, local_max, 0);

    // Inter-warp reduction via shared memory
    if (lane_id == 0) sdata[warp_id] = warp_max;
    __syncthreads();

    if (tid < 8) { // 256 threads / 32 = 8 warps
        for (int offset = 4; offset > 0; offset >>= 1) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + offset]);
        }
    }
    __syncthreads();
    float row_max = sdata[0];

    // Pass 2: Compute exp and accumulate sum
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        float val = expf(in_row[i] - row_max);
        local_sum += val;
    }

    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
        local_sum += other;
    }
    float warp_sum = __shfl_sync(0xFFFFFFFF, local_sum, 0);

    // Inter-warp reduction via shared memory
    if (lane_id == 0) sdata[warp_id] = warp_sum;
    __syncthreads();

    if (tid < 8) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            sdata[tid] += sdata[tid + offset];
        }
    }
    __syncthreads();
    float row_sum = sdata[0];

    // Pass 3: Normalize
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        out_row[i] = expf(in_row[i] - row_max) / row_sum;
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
    // Only need shared memory for warp results (8 warps max)
    size_t sharedMemSize = 32 * sizeof(float);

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
