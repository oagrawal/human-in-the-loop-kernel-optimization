import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_sources = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>

#define BLOCK_SIZE 256

__global__ void softmax_kernel(float* out, const float* x, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    __shared__ float s_max[BLOCK_SIZE];
    __shared__ float s_sum[BLOCK_SIZE];

    int tid = threadIdx.x;

    s_max[tid] = -1e30f;
    s_sum[tid] = 0.0f;
    __syncthreads();

    // Pass 1: Compute local maximum using grid-stride loop
    float local_max = -1e30f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float val = row_ptr[i];
        if (val > local_max) local_max = val;
    }
    s_max[tid] = local_max;
    __syncthreads();

    // Parallel reduction for max in shared memory
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        }
        __syncthreads();
    }
    float row_max = s_max[0];
    __syncthreads();

    // Pass 2: Compute local sum of exp(x - max)
    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        float val = expf(row_ptr[i] - row_max);
        local_sum += val;
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    // Parallel reduction for sum in shared memory
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    float row_sum = s_sum[0];
    __syncthreads();

    // Pass 3: Compute final softmax values
    for (int i = tid; i < dim; i += BLOCK_SIZE) {
        out_ptr[i] = expf(row_ptr[i] - row_max) / row_sum;
    }
}

torch::Tensor softmax_custom(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    softmax_kernel<<<batch_size, BLOCK_SIZE>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), batch_size, dim
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_custom", &softmax_custom, "Block-wise softmax with shared memory reduction");
}
"""

cpp_sources = []

_softmax_module = torch.utils.cpp_extension.load_inline(
    name="softmax_opt",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _softmax_module.softmax_custom(x.contiguous())
