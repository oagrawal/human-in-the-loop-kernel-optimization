import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

l2_norm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void l2_norm_kernel(const float* x, float* out, int batch_size, int dim) {
    int row_idx = blockIdx.x;
    if (row_idx >= batch_size) return;

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    float local_sum = 0.0f;

    for (int i = tid; i < dim; i += num_threads) {
        float val = x[(int64_t)row_idx * dim + i];
        local_sum += val * val;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = num_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    float row_sum = sdata[0];
    float inv_norm = 1.0f / sqrtf(row_sum);

    for (int i = tid; i < dim; i += num_threads) {
        out[(int64_t)row_idx * dim + i] = x[(int64_t)row_idx * dim + i] * inv_norm;
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor x) {
    auto batch_size = x.size(0);
    auto dim = x.size(1);
    auto out = torch::empty_like(x);

    const int block_size = 1024;
    const int shared_mem_size = block_size * sizeof(float);

    l2_norm_kernel<<<batch_size, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );

    return out;
}
"""

l2_norm_cpp_source = "torch::Tensor l2_norm_cuda(torch::Tensor x);"

l2_norm = load_inline(
    name="l2_norm",
    cpp_sources=l2_norm_cpp_source,
    cuda_sources=l2_norm_source,
    functions=["l2_norm_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.l2_norm = l2_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2_norm.l2_norm_cuda(x)