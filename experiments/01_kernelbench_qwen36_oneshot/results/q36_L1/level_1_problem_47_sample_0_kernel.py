import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for sum reduction
sum_reduction_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void sum_reduction_kernel(const float* input, float* output, int batch, int dim1, int dim2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = batch * dim2;
    if (idx < total_output) {
        int b = idx / dim2;
        int d2 = idx % dim2;
        float sum = 0.0f;
        const float* row = input + b * dim1 * dim2;
        for (int d1 = 0; d1 < dim1; ++d1) {
            sum += row[d1 * dim2 + d2];
        }
        output[idx] = sum;
    }
}

torch::Tensor sum_reduction_cuda(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 3, "Input must be a 3D tensor");
    TORCH_CHECK(dim == 1, "Currently only supporting reduction over dim 1");
    
    int batch = x.size(0);
    int dim1 = x.size(1);
    int dim2 = x.size(2);
    
    auto output = torch::empty({batch, 1, dim2}, torch::dtype(torch::kFloat32).device(x.device()));
    
    const int block_size = 256;
    int total_output = batch * dim2;
    int num_blocks = (total_output + block_size - 1) / block_size;
    
    sum_reduction_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), output.data_ptr<float>(), batch, dim1, dim2);
    
    return output;
}
"""

sum_reduction_cpp_source = (
    "torch::Tensor sum_reduction_cuda(torch::Tensor x, int dim);"
)

# Compile the inline CUDA code
sum_reduction = load_inline(
    name="sum_reduction",
    cpp_sources=sum_reduction_cpp_source,
    cuda_sources=sum_reduction_cuda_source,
    functions=["sum_reduction_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduction.sum_reduction_cuda(x, self.dim)