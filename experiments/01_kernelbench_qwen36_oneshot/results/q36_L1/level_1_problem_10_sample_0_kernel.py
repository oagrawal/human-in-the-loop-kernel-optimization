import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

#define BLOCK_SIZE 32
#define BLOCK_K 32

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int L) {
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    
    __shared__ float As[BLOCK_SIZE][BLOCK_K];
    __shared__ float Bs[BLOCK_K][BLOCK_SIZE];
    
    float sum = 0.0f;
    
    for (int k = 0; k < K; k += BLOCK_K) {
        if (row < M && (k + threadIdx.x) < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        
        if ((k + threadIdx.y) < K && col < L) {
            Bs[threadIdx.y][threadIdx.x] = B[(k + threadIdx.y) * L + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        
        #pragma unroll
        for (int t = 0; t < BLOCK_K; ++t) {
            sum += As[threadIdx.y][t] * Bs[t][threadIdx.x];
        }
        __syncthreads();
    }
    
    if (row < M && col < L) {
        C[row * L + col] = sum;
    }
}

torch::Tensor matmul_custom(torch::Tensor A, torch::Tensor B) {
    A = A.contiguous();
    B = B.contiguous();
    auto N = (int)A.size(0);
    auto M = (int)A.size(1);
    auto K = (int)A.size(2);
    auto L = (int)B.size(1);
    
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto C = torch::empty({N, M, L}, options);
    
    const int block_size = BLOCK_SIZE;
    dim3 grid((L + block_size - 1) / block_size, (M + block_size - 1) / block_size);
    dim3 block(block_size, block_size);
    
    for (int n = 0; n < N; ++n) {
        matmul_kernel<<<grid, block>>>(
            A.data_ptr<float>() + n * M * K,
            B.data_ptr<float>(),
            C.data_ptr<float>() + n * M * L,
            M, K, L
        );
        AT_CUDA_CHECK(cudaGetLastError());
    }
    
    return C;
}
"""

cpp_source = "torch::Tensor matmul_custom(torch::Tensor A, torch::Tensor B);"

matmul_custom_op = load_inline(
    name="matmul_custom",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["matmul_custom"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_custom = matmul_custom_op

    def forward(self, A, B):
        return self.matmul_custom.matmul_custom(A, B)