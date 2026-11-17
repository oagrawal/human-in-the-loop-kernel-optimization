import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = """
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_kernel(const float* x, float* out, int batch_size, int dim) {
    // One thread per row for maximum independence and occupancy
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = x + row * dim;
    float* out_ptr = out + row * dim;

    // Pass 1: Find max for numerical stability
    float max_val = -INFINITY;
    for (int i = 0; i < dim; ++i) {
        if (row_ptr[i] > max_val) max_val = row_ptr[i];
    }

    // Pass 2: Compute exp(x - max) and accumulate sum
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float val = expf(row_ptr[i] - max_val);
        out_ptr[i] = val;
        sum += val;
    }

    // Pass 3: Normalize by sum
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < dim; ++i) {
        out_ptr[i] *= inv_sum;
    }
}
"""

cpp_sources = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be on CUDA");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");
    
    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);

    // Launch configuration: 1 thread per row, blocks of 256 threads
    int threads = 256;
    int blocks = (batch_size + threads - 1) / threads;
    
    softmax_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim);
    return out;
}
"""

softmax_ext = load_inline(
    name='softmax_ext',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3'],
    with_cuda=True
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using a custom CUDA kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies numerically stable Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return softmax_ext.softmax_cuda(x)
