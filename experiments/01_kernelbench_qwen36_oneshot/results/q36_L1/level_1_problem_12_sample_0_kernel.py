import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

row_scale_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void row_scale_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * M;
    if (idx < total) {
        int row = idx / M;
        C[idx] = A[row] * B[idx];
    }
}

torch::Tensor row_scale_cuda(torch::Tensor A, torch::Tensor B) {
    auto N = A.size(0);
    auto M = B.size(1);
    auto C = torch::empty_like(B);
    
    const int block_size = 256;
    int total = N * M;
    int num_blocks = (total + block_size - 1) / block_size;
    
    row_scale_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N, M);
    
    return C;
}
"""

row_scale_cpp_source = (
    "torch::Tensor row_scale_cuda(torch::Tensor A, torch::Tensor B);"
)

row_scale = load_inline(
    name="row_scale",
    cpp_sources=row_scale_cpp_source,
    cuda_sources=row_scale_cuda_source,
    functions=["row_scale_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.row_scale = row_scale

    def forward(self, A, B):
        return self.row_scale.row_scale_cuda(A, B)