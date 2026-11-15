import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for optimized softmax kernels
cuda_sources = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void softmax_max_kernel(const float* __restrict__ x, float* __restrict__ max_vals, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    float local_max = -INFINITY;
    
    // Grid-stride loop for large dimensions
    for (int i = batch_idx * dim + tid; i < batch_idx * dim + dim; i += stride) {
        if (i < batch_idx * dim + dim) {
            local_max = fmaxf(local_max, x[i]);
        }
    }
    
    // Shared memory for reduction
    extern __shared__ float shared_max[];
    shared_max[tid] = local_max;
    __syncthreads();
    
    // Parallel reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }
    
    // Write result
    if (tid == 0) {
        max_vals[batch_idx] = shared_max[0];
    }
}

__global__ void softmax_normalize_kernel(const float* __restrict__ x, const float* __restrict__ max_vals, float* __restrict__ output, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    float max_val = max_vals[batch_idx];
    float local_sum = 0.0f;
    
    // Compute exp(x - max) and accumulate sum
    for (int i = batch_idx * dim + tid; i < batch_idx * dim + dim; i += stride) {
        if (i < batch_idx * dim + dim) {
            float val = expf(x[i] - max_val);
            output[i] = val; // Store exp temporarily
            local_sum += val;
        }
    }
    
    // Shared memory for reduction
    extern __shared__ float shared_sum[];
    shared_sum[tid] = local_sum;
    __syncthreads();
    
    // Parallel reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }
    
    // Broadcast sum to all threads to avoid serial bottleneck
    __shared__ float s_sum;
    if (tid == 0) {
        s_sum = shared_sum[0];
    }
    __syncthreads();
    
    // Normalize in parallel
    for (int i = batch_idx * dim + tid; i < batch_idx * dim + dim; i += stride) {
        if (i < batch_idx * dim + dim) {
            output[i] /= s_sum;
        }
    }
}

// C++ wrapper function
torch::Tensor softmax_custom(torch::Tensor x) {
    int batch_size = x.size(0);
    int dim = x.size(1);
    
    auto options = x.options();
    torch::Tensor max_vals = torch::empty({batch_size}, options);
    torch::Tensor output = torch::empty_like(x);
    
    int block_size = 1024;
    int grid_size = batch_size;
    
    // Launch max kernel
    softmax_max_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        x.data_ptr<float>(), max_vals.data_ptr<float>(), batch_size, dim);
    
    // Launch normalize kernel
    softmax_normalize_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        x.data_ptr<float>(), max_vals.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim);
    
    cudaDeviceSynchronize();
    return output;
}
"""

# C++ source code for PyTorch binding
cpp_sources = """
#include <torch/extension.h>

torch::Tensor softmax_custom(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_custom", &softmax_custom, "Custom Softmax Implementation");
}
"""

# Load the CUDA extension
softmax_module = load_inline(
    name='softmax_custom_module',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O2'],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using custom CUDA kernels.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        if not x.is_cuda:
            raise ValueError("Input tensor must be on CUDA device.")
        return softmax_module.softmax_custom(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim, device='cuda')
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed
