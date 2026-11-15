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

    // Shared memory for inter-warp reduction (8 warps max for 256 threads)
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    // Pass 1: Find row-wise maximum
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        local_max = fmaxf(local_max, in_row[i]);
    }

    // Warp-level reduction for max using shuffle primitives
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (lane_id == 0) s_max[warp_id] = local_max;
    __syncthreads();

    // Inter-warp reduction for max (warp 0)
    if (tid < 8) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + offset]);
        }
    }
    __syncthreads();
    float row_max = s_max[0];

    // Pass 2: Compute exp and accumulate sum
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        float val = expf(in_row[i] - row_max);
        local_sum += val;
    }

    // Warp-level reduction for sum
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (lane_id == 0) s_sum[warp_id] = local_sum;
    __syncthreads();

    // Inter-warp reduction for sum (warp 0)
    if (tid < 8) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            s_sum[tid] += s_sum[tid + offset];
        }
    }
    __syncthreads();
    float row_sum = s_sum[0];

    // Pass 3: Normalize
    float inv_sum = 1.0f / row_sum;
    #pragma unroll
    for (int i = tid; i < D; i += num_threads) {
        out_row[i] = expf(in_row[i] - row_max) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");

    int N = input.size(0);
    int D = input.size(1);

    auto output = torch::empty_like(input);

    int blockSize = 256;
    int gridSize = N;
    // Shared memory: 8 floats for max reduction + 8 floats for sum reduction
    size_t sharedMemSize = 16 * sizeof(float);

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
