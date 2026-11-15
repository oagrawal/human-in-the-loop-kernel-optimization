import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int D) {
    int idx = blockIdx.x;
    if (idx >= N) return;

    const float* row_x = x + idx * D;
    float* row_out = out + idx * D;

    // Shared memory for block-wide reductions (fixed block size of 256)
    __shared__ float s_max[256];
    __shared__ float s_sum[256];

    float local_max = -1e38f;
    float local_sum = 0.0f;

    // Pass 1: Find local max across assigned elements
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float val = row_x[j];
        if (val > local_max) local_max = val;
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();

    // Block reduction for max (tree-based)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (s_max[threadIdx.x + s] > s_max[threadIdx.x])
                s_max[threadIdx.x] = s_max[threadIdx.x + s];
        }
        __syncthreads();
    }
    float global_max = s_max[0];

    // Pass 2: Compute exp and local sum
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float val = expf(row_x[j] - global_max);
        local_sum += val;
    }
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();

    // Block reduction for sum (tree-based)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float global_sum = s_sum[0];

    // Pass 3: Divide by sum and write output
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        row_out[j] = expf(row_x[j] - global_max) / global_sum;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

void softmax_cuda_forward(torch::Tensor x, torch::Tensor out) {
    int N = x.size(0);
    int D = x.size(1);

    int block = 256;
    int grid = N;

    softmax_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, D);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &softmax_cuda_forward, "Softmax forward (CUDA)");
}
"""

# Load the custom CUDA extension inline
softmax_ext = load_inline(
    name="softmax_cuda_ext",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3", "-arch=sm_80", "--expt-relaxed-constexpr"]
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using inline CUDA.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        if not x.is_contiguous():
            x = x.contiguous()
        out = torch.empty_like(x)
        softmax_ext.forward(x, out)
        return out
