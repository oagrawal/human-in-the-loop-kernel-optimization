import torch
import torch.nn as nn
import torch.utils.cpp_extension

cuda_sources = r"""
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_threads = blockDim.x;

    extern __shared__ float sdata[];

    float max_val = -INFINITY;
    float sum = 0.0f;

    // First pass: compute max and sum of exp(x - max) using grid-stride loop
    for (int i = tid; i < D; i += n_threads) {
        float val = x[row * D + i];
        float new_max = fmaxf(max_val, val);
        sum *= expf(max_val - new_max);
        max_val = new_max;
        sum += expf(val - new_max);
    }

    sdata[tid] = max_val;
    sdata[tid + n_threads] = sum;
    __syncthreads();

    // Parallel reduction for max
    for (int stride = n_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }

    // Parallel reduction for sum
    for (int stride = n_threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid + n_threads] += sdata[tid + stride + n_threads];
        }
        __syncthreads();
    }

    // Broadcast row max and sum
    __syncthreads();
    float row_max = sdata[0];
    float row_sum = sdata[n_threads];
    __syncthreads();

    // Second pass: compute softmax output
    for (int i = tid; i < D; i += n_threads) {
        float val = x[row * D + i];
        out[row * D + i] = expf(val - row_max) / row_sum;
    }
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor softmax_op(torch::Tensor x) {
    int batch_size = x.size(0);
    int dim = x.size(1);
    auto out = torch::empty_like(x);
    
    int block = 256;
    int grid = batch_size;
    softmax_kernel<<<grid, block, 2 * block * sizeof(float), 0>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), dim
    );
    return out;
}
"""

softmax_ext = torch.utils.cpp_extension.load_inline(
    name="softmax_ext",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["softmax_op"],
    extra_cuda_cflags=["-O2"]
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation.
    Optimized with inline CUDA C++ for reduced overhead and memory bandwidth efficiency.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using a custom CUDA kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return softmax_ext.softmax_op(x)
