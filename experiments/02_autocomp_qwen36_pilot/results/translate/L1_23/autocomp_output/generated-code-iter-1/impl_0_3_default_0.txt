import torch
import torch.nn as nn
import torch.utils.cpp_extension

cpp_sources = r"""
#include <torch/extension.h>
#include <limits>

torch::Tensor compute_softmax_max(torch::Tensor x);
torch::Tensor apply_softmax(torch::Tensor x, torch::Tensor max_vals);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("compute_softmax_max", &compute_softmax_max, "Compute max for softmax");
    m.def("apply_softmax", &apply_softmax, "Apply softmax to compute final result");
}
"""

cuda_sources = r"""
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <limits>

template <typename T>
__global__ void softmax_max_kernel(const T* x, T* max_vals, int64_t batch_size, int64_t dim) {
    int64_t idx = blockIdx.x;
    if (idx >= batch_size) return;

    const T* row = x + idx * dim;
    T local_max = -std::numeric_limits<T>::infinity();

    // Parallel reduction for max across the row
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        local_max = max(local_max, row[i]);
    }

    __shared__ T sdata[256];
    sdata[threadIdx.x] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = max(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        max_vals[idx] = sdata[0];
    }
}

template <typename T>
__global__ void softmax_kernel(const T* x, const T* max_vals, T* out, int64_t batch_size, int64_t dim) {
    int64_t idx = blockIdx.x;
    if (idx >= batch_size) return;

    const T* row = x + idx * dim;
    T max_val = max_vals[idx];
    T local_sum = 0.0;

    // Pass 1: Compute sum of exponentials
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        local_sum += expf((float)row[i] - (float)max_val);
    }

    __shared__ T sdata[256];
    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // sdata[0] now holds the correct reduced sum for all threads
    T global_sum = sdata[0];
    if (global_sum == 0.0f) global_sum = 1.0f;

    // Pass 2: Compute final softmax values
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        out[idx * dim + i] = expf((float)row[i] - (float)max_val) / global_sum;
    }
}

torch::Tensor compute_softmax_max(torch::Tensor x) {
    int64_t batch_size = x.size(0);
    int64_t dim = x.size(1);
    torch::Tensor max_vals = torch::empty({batch_size}, x.options());

    int block_size = 256;
    int grid_size = batch_size;

    softmax_max_kernel<float><<<grid_size, block_size>>>(
        x.data_ptr<float>(), max_vals.data_ptr<float>(), batch_size, dim
    );
    return max_vals;
}

torch::Tensor apply_softmax(torch::Tensor x, torch::Tensor max_vals) {
    int64_t batch_size = x.size(0);
    int64_t dim = x.size(1);
    torch::Tensor out = torch::empty_like(x);

    int block_size = 256;
    int grid_size = batch_size;

    softmax_kernel<float><<<grid_size, block_size>>>(
        x.data_ptr<float>(), max_vals.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim
    );
    return out;
}
"""

# Compile and load the custom CUDA module inline
mod = torch.utils.cpp_extension.load_inline(
    name="softmax_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3", "-arch=sm_80", "-use_fast_math"],
    extra_cflags=["-O3"]
)


class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using custom CUDA kernels.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using custom CUDA kernels.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        if x.numel() == 0:
            return x
        
        # Ensure tensor is contiguous for coalesced memory access
        x = x.contiguous()
        
        # Compute row-wise maximums
        max_vals = mod.compute_softmax_max(x)
        
        # Apply softmax using the computed maximums
        out = mod.apply_softmax(x, max_vals)
        
        return out
