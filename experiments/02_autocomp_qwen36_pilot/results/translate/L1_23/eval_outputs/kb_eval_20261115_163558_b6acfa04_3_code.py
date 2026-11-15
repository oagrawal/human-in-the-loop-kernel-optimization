import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA source code for custom softmax
cuda_sources = r"""
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

// Kernel 1: Compute row-wise maximum
__global__ void softmax_max_kernel(const float* x, float* max_vals, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    float local_max = -INFINITY;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Grid-stride loop over the row
    for (int i = tid; i < dim; i += stride) {
        float val = x[batch_idx * dim + i];
        if (val > local_max) {
            local_max = val;
        }
    }
    
    // Shared memory for block reduction
    extern __shared__ float sdata[];
    sdata[tid] = local_max;
    __syncthreads();
    
    // Parallel reduction for max
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] > sdata[tid]) {
                sdata[tid] = sdata[tid + s];
            }
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        max_vals[batch_idx] = sdata[0];
    }
}

// Kernel 2: Compute exp and sum
__global__ void softmax_exp_sum_kernel(const float* x, const float* max_vals, float* sum_vals, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    float max_val = max_vals[batch_idx];
    float local_sum = 0.0f;
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Grid-stride loop
    for (int i = tid; i < dim; i += stride) {
        float val = x[batch_idx * dim + i];
        local_sum += expf(val - max_val);
    }
    
    // Shared memory for block reduction
    extern __shared__ float sdata[];
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Parallel reduction for sum
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        sum_vals[batch_idx] = sdata[0];
    }
}

// Kernel 3: Normalize
__global__ void softmax_normalize_kernel(const float* x, const float* max_vals, const float* sum_vals, float* out, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;
    
    float sum_val = sum_vals[batch_idx];
    float max_val = max_vals[batch_idx];
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Grid-stride loop
    for (int i = tid; i < dim; i += stride) {
        float val = x[batch_idx * dim + i];
        out[batch_idx * dim + i] = expf(val - max_val) / sum_val;
    }
}

// Host function to launch kernels
void softmax_cuda(const float* x, float* out, int batch_size, int dim) {
    float* max_vals = nullptr;
    float* sum_vals = nullptr;
    
    cudaMalloc(&max_vals, batch_size * sizeof(float));
    cudaMalloc(&sum_vals, batch_size * sizeof(float));
    
    int threads = 1024;
    dim3 blocks(batch_size);
    dim3 shared_mem(threads * sizeof(float));
    
    // Pass 1: Compute max
    softmax_max_kernel<<<blocks, threads, shared_mem>>>(x, max_vals, batch_size, dim);
    
    // Pass 2: Compute exp and sum
    softmax_exp_sum_kernel<<<blocks, threads, shared_mem>>>(x, max_vals, sum_vals, batch_size, dim);
    
    // Pass 3: Normalize
    softmax_normalize_kernel<<<blocks, threads>>>(x, max_vals, sum_vals, out, batch_size, dim);
    
    cudaFree(max_vals);
    cudaFree(sum_vals);
}
"""

# C++ source code with PYBIND11 binding
cpp_sources = r"""
#include <torch/extension.h>

void softmax_cuda(const float* x, float* out, int batch_size, int dim);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_cuda", &softmax_cuda, "Custom Softmax CUDA Kernel");
}
"""

# Load the custom extension
softmax_module = torch.utils.cpp_extension.load_inline(
    name="softmax_cuda_module",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=["-O3"],
    verbose=False
)

class ModelNew(nn.Module):
    """
    Simple model that performs a Softmax activation using a custom CUDA kernel.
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
        if x.device.type != "cuda":
            raise ValueError("Input tensor must be on CUDA device.")
        
        batch_size, dim = x.shape
        out = torch.empty_like(x)
        
        # Ensure contiguous memory layout for efficient kernel access
        x_contiguous = x.contiguous()
        
        # Call the custom CUDA kernel
        softmax_module.softmax_cuda(
            x_contiguous.data_ptr(),
            out.data_ptr(),
            int(batch_size),
            int(dim)
        )
        
        return out

if __name__ == "__main__":
    batch_size = 4096
    dim = 393216
    
    # Create input tensor on GPU
    x = torch.rand(batch_size, dim, device="cuda")
    
    # Create model and apply softmax
    model = ModelNew()
    model = model.cuda()
    
    # Warmup
    with torch.no_grad():
        _ = model(x)
    
    # Measure latency
    import time
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        out = model(x)
    torch.cuda.synchronize()
    end = time.time()
    
    print(f"Custom Softmax Latency: {end - start:.4f} seconds")
    
    # Verify correctness against torch.softmax
    expected = torch.softmax(x, dim=1)
    diff = torch.abs(out - expected).max().item()
    print(f"Max numerical difference: {diff:.2e}")
