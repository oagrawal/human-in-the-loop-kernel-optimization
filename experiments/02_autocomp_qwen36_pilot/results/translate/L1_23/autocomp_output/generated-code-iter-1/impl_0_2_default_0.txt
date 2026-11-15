import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math.h>
#include <torch/extension.h>

__global__ void softmax_kernel(const float* x, float* out, int batch_size, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;
    
    // Pass 1: Find row-wise maximum for numerical stability
    float max_val = -1e30f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float val = x[row * dim + j];
        if (val > max_val) max_val = val;
    }
    
    // Block reduction for max using shared memory
    __shared__ float s_max[256];
    s_max[threadIdx.x] = max_val;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_max[threadIdx.x] = s_max[threadIdx.x] > s_max[threadIdx.x + s] ? s_max[threadIdx.x] : s_max[threadIdx.x + s];
        }
        __syncthreads();
    }
    max_val = s_max[0];
    
    // Pass 2: Compute exp(x - max) and accumulate sum
    float sum = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        sum += expf(x[row * dim + j] - max_val);
    }
    
    // Block reduction for sum using shared memory
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    sum = s_sum[0];
    
    // Pass 3: Normalize output
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        out[row * dim + j] = expf(x[row * dim + j] - max_val) / sum;
    }
}

torch::Tensor custom_softmax(torch::Tensor x) {
    auto options = x.options();
    int batch_size = x.size(0);
    int dim = x.size(1);
    torch::Tensor out = torch::empty_like(x);
    
    int block = 256;
    int grid = batch_size;
    
    softmax_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim);
    return out;
}
"""

cpp_sources = r"""
#include <torch/extension.h>
torch::Tensor custom_softmax(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("custom_softmax", &custom_softmax, "Custom softmax implementation");
}
"""

# Load inline CUDA extension
custom_module = load_inline(
    name='custom_softmax_ext',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O3'],
    extra_cflags=['-std=c++17']
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using inline CUDA.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies custom CUDA Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        if x.device.type != 'cuda':
            x = x.cuda()
        return custom_module.custom_softmax(x)
