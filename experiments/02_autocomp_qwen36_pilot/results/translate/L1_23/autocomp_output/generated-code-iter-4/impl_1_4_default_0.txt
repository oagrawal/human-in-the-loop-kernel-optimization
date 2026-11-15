import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Optimization: Vectorized Memory Access with Read-Only Data Cache Bypass
// Forces 128-bit transactions and routes reads to the dedicated RO cache, 
// bypassing L1/L2 pollution and maximizing memory throughput on A100.
__launch_bounds__(256, 4)
__global__ void softmax_kernel(const float* __restrict__ input, float* __restrict__ output, int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x;
    int blockSize = blockDim.x;

    extern __shared__ float sdata[];
    float* s_max = sdata;
    float* s_sum = sdata + blockSize;

    // Vectorized access setup
    int num_vec = D >> 2;       // D / 4
    int vec_stride = blockSize << 2; // blockSize * 4

    // Pass 1: Row-wise maximum with vectorized reads & RO cache
    float4 local_max4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    #pragma unroll
    for (int i = tid << 2; i < (num_vec << 2); i += vec_stride) {
        const float4* vec_ptr = (const float4*)&input[row * D + i];
        float4 val = __ldg(vec_ptr);
        local_max4.x = fmaxf(local_max4.x, val.x);
        local_max4.y = fmaxf(local_max4.y, val.y);
        local_max4.z = fmaxf(local_max4.z, val.z);
        local_max4.w = fmaxf(local_max4.w, val.w);
    }
    float local_max = fmaxf(fmaxf(local_max4.x, local_max4.y), fmaxf(local_max4.z, local_max4.w));

    // Handle remainder elements
    for (int i = (num_vec << 2) + tid; i < D; i += blockSize) {
        local_max = fmaxf(local_max, __ldg(&input[row * D + i]));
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
    float4 local_sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = tid << 2; i < (num_vec << 2); i += vec_stride) {
        const float4* vec_ptr = (const float4*)&input[row * D + i];
        float4 val = __ldg(vec_ptr);
        float4 e = make_float4(
            expf(val.x - row_max),
            expf(val.y - row_max),
            expf(val.z - row_max),
            expf(val.w - row_max)
        );
        local_sum4.x += e.x;
        local_sum4.y += e.y;
        local_sum4.z += e.z;
        local_sum4.w += e.w;
    }
    float local_sum = local_sum4.x + local_sum4.y + local_sum4.z + local_sum4.w;

    for (int i = (num_vec << 2) + tid; i < D; i += blockSize) {
        local_sum += expf(__ldg(&input[row * D + i]) - row_max);
    }

    s_sum[tid] = local_sum;
    __syncthreads();
    #pragma unroll
    for (int s = blockSize >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float row_sum = s_sum[0];

    // Pass 3: Normalize with vectorized writes
    for (int i = tid << 2; i < (num_vec << 2); i += vec_stride) {
        const float4* vec_ptr = (const float4*)&input[row * D + i];
        float4 val = __ldg(vec_ptr);
        float4 e = make_float4(
            expf(val.x - row_max),
            expf(val.y - row_max),
            expf(val.z - row_max),
            expf(val.w - row_max)
        );
        float4 out_vec = make_float4(e.x, e.y, e.z, e.w) / row_sum;
        *(float4*)&output[row * D + i] = out_vec;
    }
    for (int i = (num_vec << 2) + tid; i < D; i += blockSize) {
        output[row * D + i] = expf(__ldg(&input[row * D + i]) - row_max) / row_sum;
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
