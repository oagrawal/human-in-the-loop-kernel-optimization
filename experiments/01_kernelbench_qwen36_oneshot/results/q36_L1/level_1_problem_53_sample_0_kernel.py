import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for min reduction over the last dimension
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void min_reduce_kernel(const float* input, float* output, int N, int K, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * K;
    if (idx < total_elements) {
        int n = idx / K;
        int k = idx % K;
        
        // Base pointer for the current (n, k) slice along the last dimension
        const float* slice = input + n * K * M + k * M;
        
        float min_val = slice[0];
        for (int i = 1; i < M; ++i) {
            if (slice[i] < min_val) {
                min_val = slice[i];
            }
        }
        output[idx] = min_val;
    }
}

torch::Tensor min_reduce_cuda(torch::Tensor x, int dim) {
    // Assumes x is contiguous and 3D with shape (N, K, M)
    auto shape = x.sizes();
    int N = shape[0];
    int K = shape[1];
    int M = shape[2];
    
    auto output = torch::empty({N, K}, x.options());
    
    const int block_size = 256;
    int total_elements = N * K;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    min_reduce_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), output.data_ptr<float>(), N, K, M);
    
    return output;
}
"""

cpp_source = "torch::Tensor min_reduce_cuda(torch::Tensor x, int dim);"

# Compile the inline CUDA code for min reduction
min_reduce_lib = load_inline(
    name="min_reduce_lib",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["min_reduce_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcudart"],
)

class ModelNew(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.min_reduce = min_reduce_lib.min_reduce_cuda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If the reduction dimension is not the last one, permute it to the last position
        if self.dim != x.dim() - 1:
            dims = list(range(x.dim()))
            dims.remove(self.dim)
            dims.append(self.dim)
            x = x.permute(dims).contiguous()
        
        # Call the custom CUDA kernel
        return self.min_reduce(x, self.dim)