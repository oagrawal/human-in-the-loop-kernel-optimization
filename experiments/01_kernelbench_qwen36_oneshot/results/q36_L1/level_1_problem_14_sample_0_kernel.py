import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

upper_triangular_matmul_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__global__ void upper_triangular_matmul_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];
    
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N || j >= N) return;
    if (i > j) {
        C[i * N + j] = 0.0f;
        return;
    }
    
    float sum = 0.0f;
    for (int k = 0; k < N; k += BLOCK_SIZE) {
        if (i < N && k + threadIdx.x < N) {
            As[threadIdx.y][threadIdx.x] = A[i * N + k + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        if (k + threadIdx.y < N && j < N) {
            Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * N + j];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        
        for (int p = 0; p < BLOCK_SIZE; ++p) {
            sum += As[threadIdx.y][p] * Bs[p][threadIdx.x];
        }
        __syncthreads();
    }
    C[i * N + j] = sum;
}

torch::Tensor upper_triangular_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto out = torch::zeros_like(A);
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    upper_triangular_matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), N);
    
    return out;
}
"""

upper_triangular_matmul_cpp_source = (
    "torch::Tensor upper_triangular_matmul_cuda(torch::Tensor A, torch::Tensor B);"
)

upper_triangular_matmul = load_inline(
    name="upper_triangular_matmul",
    cpp_sources=upper_triangular_matmul_cpp_source,
    cuda_sources=upper_triangular_matmul_source,
    functions=["upper_triangular_matmul_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul = upper_triangular_matmul

    def forward(self, A, B):
        return self.matmul.upper_triangular_matmul_cuda(A, B)