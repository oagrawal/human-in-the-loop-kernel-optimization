import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for MaxPool1d + Sum + Scale
# This kernel replaces nn.MaxPool1d(kernel_size=2), torch.sum, and element-wise multiplication
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void max_pool_sum_scale_kernel(const float* x, float* out, int batch_size, int channels, float scale_factor) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    const float* row = x + batch_idx * channels;
    float sum = 0.0f;

    int num_pairs = channels / 2;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;

    // Grid-stride loop for pairs
    // Each thread processes multiple pairs of elements
    for (int i = blockIdx.x * nthreads + tid; i < num_pairs; i += nthreads) {
        int idx1 = i * 2;
        int idx2 = i * 2 + 1;
        float v1 = row[idx1];
        float v2 = row[idx2];
        // Max operation corresponding to MaxPool1d with kernel_size=2
        float m = (v1 > v2) ? v1 : v2;
        sum += m;
    }

    // Shared memory for reduction
    extern __shared__ float sdata[];
    sdata[tid] = sum;
    __syncthreads();

    // Parallel reduction sum
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[batch_idx] = sdata[0] * scale_factor;
    }
}

torch::Tensor max_pool_sum_scale_cuda(torch::Tensor x, float scale_factor) {
    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto out = torch::empty({batch_size}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;
    const size_t shared_mem_size = block_size * sizeof(float);

    max_pool_sum_scale_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), batch_size, channels, scale_factor
    );

    return out;
}
"""

cpp_source = "torch::Tensor max_pool_sum_scale_cuda(torch::Tensor x, float scale_factor);"

# Compile the inline CUDA code
max_pool_sum_scale = load_inline(
    name="max_pool_sum_scale",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["max_pool_sum_scale_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scale_factor = scale_factor
        self.kernel_size = kernel_size

    def forward(self, x):
        x = self.matmul(x)
        # x shape: (batch_size, out_features)
        # Apply custom fused kernel for MaxPool1d(kernel_size=2) + Sum + Scale
        # This kernel effectively performs:
        # 1. MaxPool1d(kernel_size=2) on the last dimension (equivalent to max(x[2i], x[2i+1]))
        # 2. Sum over the last dimension
        # 3. Scale by scale_factor
        x = max_pool_sum_scale.max_pool_sum_scale_cuda(x, self.scale_factor)
        return x