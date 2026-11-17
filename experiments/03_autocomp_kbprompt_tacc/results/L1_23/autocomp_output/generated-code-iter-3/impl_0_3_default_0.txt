import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/device/device_segmented_reduce.cuh>
#include <cmath>
#include <cfloat>

// Kernel for computing exp(x - row_max)
template <typename T>
__global__ void softmax_exp_kernel(const T* __restrict__ x, T* __restrict__ out,
                                   const T* __restrict__ row_max, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * dim;
    if (idx < total) {
        int row = idx / dim;
        out[idx] = expf(x[idx] - row_max[row]);
    }
}

// Kernel for dividing by row_sum
template <typename T>
__global__ void softmax_div_kernel(const T* __restrict__ x, T* __restrict__ out,
                                   const T* __restrict__ row_sum, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * dim;
    if (idx < total) {
        int row = idx / dim;
        out[idx] = x[idx] / row_sum[row];
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.dim() == 2, "Input must be a 2D tensor");

    auto out = torch::empty_like(x);
    int batch_size = x.size(0);
    int dim = x.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    float* x_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    // Allocate intermediate buffers using PyTorch's CUDA memory pool for efficiency
    auto d_max_tensor = torch::empty({batch_size}, x.options().dtype(torch::kFloat32));
    auto d_sum_tensor = torch::empty({batch_size}, x.options().dtype(torch::kFloat32));
    float* d_max = d_max_tensor.data_ptr<float>();
    float* d_sum = d_sum_tensor.data_ptr<float>();

    void* d_temp = nullptr;
    size_t temp_storage_bytes = 0;

    // Pass 1: Row-wise maximum using CUB DeviceSegmentedReduce
    cub::DeviceSegmentedReduce::Reduce(nullptr, temp_storage_bytes,
                                       x_ptr, d_max, batch_size, dim,
                                       cub::Max(), -FLT_MAX, stream);
    auto d_temp_tensor = torch::empty({temp_storage_bytes}, x.options().dtype(torch::kUInt8));
    d_temp = d_temp_tensor.data_ptr<void>();

    cub::DeviceSegmentedReduce::Reduce(d_temp, temp_storage_bytes,
                                       x_ptr, d_max, batch_size, dim,
                                       cub::Max(), -FLT_MAX, stream);

    // Pass 2: Compute exp(x - max) using a lightweight grid-stride kernel
    int block_size = 256;
    int grid_size = (batch_size * dim + block_size - 1) / block_size;
    softmax_exp_kernel<<<grid_size, block_size, 0, stream>>>(x_ptr, out_ptr, d_max, batch_size, dim);

    // Pass 3: Row-wise sum of exponentials using CUB DeviceSegmentedReduce
    temp_storage_bytes = 0;
    cub::DeviceSegmentedReduce::Reduce(nullptr, temp_storage_bytes,
                                       out_ptr, d_sum, batch_size, dim,
                                       cub::Sum(), 0.0f, stream);
    
    // Reallocate temporary storage if needed
    if (temp_storage_bytes > d_temp_tensor.numel()) {
        d_temp_tensor = torch::empty({temp_storage_bytes}, x.options().dtype(torch::kUInt8));
        d_temp = d_temp_tensor.data_ptr<void>();
    }
    cub::DeviceSegmentedReduce::Reduce(d_temp, temp_storage_bytes,
                                       out_ptr, d_sum, batch_size, dim,
                                       cub::Sum(), 0.0f, stream);

    // Pass 4: Normalize by dividing each element by its row sum
    softmax_div_kernel<<<grid_size, block_size, 0, stream>>>(out_ptr, out_ptr, d_sum, batch_size, dim);

    return out;
}
"""

cpp_sources = "torch::Tensor softmax_cuda(torch::Tensor x);"

# Load the custom CUDA extension
module = load_inline(
    name='softmax_custom',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['softmax_cuda'],
    extra_cuda_cflags=['-O3', '-use_fast_math'],
    extra_cflags=[''],
    with_cuda=True
)


class ModelNew(nn.Module):
    """
    Optimized model that performs row-wise Softmax using CUB for reductions
    and lightweight CUDA kernels for element-wise operations.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using optimized CUDA C++.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return module.softmax_cuda(x)
