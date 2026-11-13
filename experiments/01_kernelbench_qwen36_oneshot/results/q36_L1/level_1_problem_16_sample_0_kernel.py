import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gemm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 8

__global__ void matmul_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BLOCK_M][BLOCK_K];
    __shared__ float Bs[BLOCK_K][BLOCK_N];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * BLOCK_M + ty;
    int col = bx * BLOCK_N + tx;

    float c_reg = 0.0f;

    for (int k = 0; k < (K + BLOCK_K - 1) / BLOCK_K; ++k) {
        int a_idx = (k * BLOCK_K + tx) * M + row;
        As[ty][tx] = (row < M && (k * BLOCK_K + tx) < K) ? A[a_idx] : 0.0f;
        
        int b_idx = (k * BLOCK_K + tx) * N + col;
        Bs[tx][ty] = (col < N && (k * BLOCK_K + tx) < K) ? B[b_idx] : 0.0f;
        
        __syncthreads();
        
        for (int i = 0; i < BLOCK_K; ++i) {
            c_reg += As[ty][i] * Bs[i][tx];
        }
        
        __syncthreads();
    }
    
    if (row < M && col < N) {
        C[row * N + col] = c_reg;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(1);
    int N = B.size(1);
    int K = A.size(0);
    
    auto C = torch::zeros({M, N}, A.options());
    
    dim3 block(BLOCK_M, BLOCK_N);
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
    
    matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    
    return C;
}
"""

gemm_cpp_source = "torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);"

matmul_cuda = load_inline(
    name="matmul_cuda",
    cpp_sources=gemm_cpp_source,
    cuda_sources=gemm_source,
    functions=["matmul_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matmul_cuda(A, B)

def get_inputs():
    M = 1024 * 2
    K = 4096 * 2
    N = 2048 * 2
    A = torch.rand(K, M).cuda()
    B = torch.rand(K, N).cuda()
    return [A, B]

def get_init_inputs():
    return []