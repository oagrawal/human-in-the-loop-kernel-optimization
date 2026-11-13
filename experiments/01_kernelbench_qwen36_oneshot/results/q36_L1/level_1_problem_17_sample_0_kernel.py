import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for matrix multiplication
matmul_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE_M 16
#define TILE_N 16
#define TILE_K 16

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sB[TILE_N][TILE_K];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int row = by * TILE_M + ty;
    int col = bx * TILE_N + tx;

    float sum = 0.0f;

    for (int k = 0; k < K; k += TILE_K) {
        // Load A
        if (row < M && k + tx < K) {
            sA[ty][tx] = A[row * K + k + tx];
        } else {
            sA[ty][tx] = 0.0f;
        }

        // Load B
        if (col < N && k + ty < K) {
            sB[tx][ty] = B[col * K + k + ty];
        } else {
            sB[tx][ty] = 0.0f;
        }

        __syncthreads();

        for (int q = 0; q < TILE_K; ++q) {
            sum += sA[ty][q] * sB[tx][q];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto N = B.size(0);
    auto K = A.size(1);

    auto out = torch::empty({M, N}, torch::dtype(torch::kFloat32).device(torch::kCUDA));

    const int block_size_x = TILE_N;
    const int block_size_y = TILE_M;
    const int num_blocks_x = (N + block_size_x - 1) / block_size_x;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    dim3 block_dim(block_size_x, block_size_y);
    dim3 grid_dim(num_blocks_x, num_blocks_y);

    matmul_kernel<<<grid_dim, block_dim>>>(A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, N, K);

    return out;
}
"""

matmul_cpp_source = (
    "torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);"
)

# Compile the inline CUDA code for matrix multiplication
matmul = load_inline(
    name="matmul",
    cpp_sources=matmul_cpp_source,
    cuda_sources=matmul_source,
    functions=["matmul_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul = matmul

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul.matmul_cuda(A, B)