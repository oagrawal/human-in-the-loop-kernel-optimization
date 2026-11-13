import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for masked cumulative sum
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdexcept>

__global__ void cumsum_masked_kernel(const float* x, const bool* mask, float* out, int stride, int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_val = stride;
    
    // Grid-stride loop to handle large tensors
    for (int i = idx; i < numel; i += blockDim.x * gridDim.x) {
        float val = x[i];
        // mask is stored as bool (0 or 1)
        if (mask[i]) {
            // mask is true, value remains x[i]
        } else {
            // mask is false, value becomes 0
            val = 0.0f;
        }
        
        float prev = 0.0f;
        // Check if there is a previous element along the dimension
        if (i >= stride_val) {
            prev = out[i - stride_val];
        }
        
        out[i] = prev + val;
    }
}

torch::Tensor cumsum_masked_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    auto numel = x.numel();
    auto out = torch::zeros_like(x);
    
    // Get the stride for the specified dimension
    // Assuming contiguous tensors for performance
    int stride = static_cast<int>(x.stride(dim));
    
    const int block_size = 256;
    const int num_blocks = (numel + block_size - 1) / block_size;
    
    // Launch the kernel
    cumsum_masked_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mask.data_ptr<bool>(), out.data_ptr<float>(), stride, numel);
    
    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }
    
    return out;
}
"""

cpp_source = "torch::Tensor cumsum_masked_cuda(torch::Tensor x, torch::Tensor mask, int dim);"

# Compile the inline CUDA code
cumsum_masked = load_inline(
    name="cumsum_masked",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["cumsum_masked_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return cumsum_masked.cumsum_masked_cuda(x, mask, self.dim)