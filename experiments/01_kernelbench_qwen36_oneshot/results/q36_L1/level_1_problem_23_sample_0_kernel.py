import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for optimized softmax
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

#define BLOCK_SIZE 256
#define MAX_FLOAT 3.402823466e+38

__global__ void find_max_kernel(const float* x, float* max_vals, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row_idx = blockIdx.y;
    
    if (row_idx < batch_size) {
        float local_max = -MAX_FLOAT;
        int start = idx * dim;
        int end = start + dim;
        
        // Grid-stride loop to process all elements in the row
        for (int i = start; i < end; i += blockDim.x) {
            if (i < end) {
                float val = x[i];
                if (val > local_max) {
                    local_max = val;
                }
            }
        }
        
        // Shared memory for block reduction
        extern __shared__ float shared_mem[];
        float* sdata = shared_mem;
        sdata[threadIdx.x] = local_max;
        __syncthreads();
        
        // Parallel reduction for max
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                if (sdata[threadIdx.x + s] > sdata[threadIdx.x]) {
                    sdata[threadIdx.x] = sdata[threadIdx.x + s];
                }
            }
            __syncthreads();
        }
        
        // Write block max to global memory
        if (threadIdx.x == 0) {
            atomicMax((int*)&max_vals[row_idx], __float_as_int(sdata[0]));
        }
    }
}

__global__ void compute_softmax_kernel(const float* x, const float* max_vals, float* out, float* sum_buffer, int batch_size, int dim) {
    int row_idx = blockIdx.y;
    int start_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row_idx < batch_size) {
        float max_val = max_vals[row_idx];
        float local_sum = 0.0f;
        
        // Process row with grid-stride loop
        for (int i = start_idx; i < dim; i += blockDim.x) {
            float val = x[i];
            float exp_val = expf(val - max_val);
            out[i] = exp_val;
            local_sum += exp_val;
        }
        
        // Shared memory for sum reduction
        extern __shared__ float sdata[];
        sdata[threadIdx.x] = local_sum;
        __syncthreads();
        
        // Parallel reduction for sum
        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
            __syncthreads();
        }
        
        // Write block sum to buffer
        if (threadIdx.x == 0) {
            sum_buffer[row_idx * gridDim.x + blockIdx.x] = sdata[0];
        }
    }
}

__global__ void reduce_sum_kernel(const float* sum_buffer, float* row_sums, int batch_size, int num_blocks_per_row) {
    int row_idx = blockIdx.x;
    if (row_idx < batch_size) {
        float sum = 0.0f;
        for (int i = 0; i < num_blocks_per_row; ++i) {
            sum += sum_buffer[row_idx * num_blocks_per_row + i];
        }
        row_sums[row_idx] = sum;
    }
}

__global__ void normalize_kernel(const float* out, const float* row_sums, float* result, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row_idx = blockIdx.y;
    
    if (row_idx < batch_size) {
        float sum = row_sums[row_idx];
        int start = idx * dim;
        int end = start + dim;
        
        for (int i = start; i < end; i += blockDim.x) {
            if (i < end) {
                result[i] = out[i] / sum;
            }
        }
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    auto device = x.device();
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    
    int batch_size = x.size(0);
    int dim = x.size(1);
    
    // Allocate tensors
    auto max_vals = torch::full({batch_size}, -MAX_FLOAT, options);
    auto out = torch::empty_like(x);
    int num_blocks_per_row = (dim + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto sum_buffer = torch::empty({batch_size, num_blocks_per_row}, options);
    auto row_sums = torch::empty({batch_size}, options);
    
    dim3 blocks_per_row(num_blocks_per_row, batch_size);
    dim3 threads_per_block(BLOCK_SIZE);
    
    // Kernel 1: Find max
    find_max_kernel<<<blocks_per_row, threads_per_block, BLOCK_SIZE * sizeof(float)>>>(x.data_ptr<float>(), max_vals.data_ptr<float>(), batch_size, dim);
    
    // Kernel 2: Compute exp and local sums
    compute_softmax_kernel<<<blocks_per_row, threads_per_block, BLOCK_SIZE * sizeof(float)>>>(x.data_ptr<float>(), max_vals.data_ptr<float>(), out.data_ptr<float>(), sum_buffer.data_ptr<float>(), batch_size, dim);
    
    // Kernel 3: Reduce sums
    reduce_sum_kernel<<<batch_size, 256>>>(sum_buffer.data_ptr<float>(), row_sums.data_ptr<float>(), batch_size, num_blocks_per_row);
    
    // Kernel 4: Normalize
    normalize_kernel<<<blocks_per_row, threads_per_block>>>(out.data_ptr<float>(), row_sums.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim);
    
    return out;
}
"""

cpp_source = "torch::Tensor softmax_cuda(torch::Tensor x);"

# Load the inline CUDA extension
softmax_module = load_inline(
    name="softmax_module",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["softmax_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"]
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using custom CUDA operators.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.softmax_func = softmax_module.softmax_cuda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies optimized Softmax activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return self.softmax_func(x)