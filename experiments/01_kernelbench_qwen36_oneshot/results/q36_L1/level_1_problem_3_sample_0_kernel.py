import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define BLOCK_K 16

__global__ void batched_matmul_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int batch_size, int m, int k, int n) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int row_start = blockIdx.y * BLOCK_M;
    int col_start = blockIdx.z * BLOCK_N;

    extern __shared__ float shared_mem[];
    float* As = shared_mem;
    float* Bs = shared_mem + BLOCK_M * BLOCK_K;

    float sum = 0.0f;

    for (int k_tile = 0; k_tile < (k + BLOCK_K - 1) / BLOCK_K; ++k_tile) {
        int a_row = row_start + threadIdx.y;
        int a_col = k_tile * BLOCK_K + threadIdx.x;
        if (a_row < m && a_col < k) {
            As[threadIdx.y * BLOCK_K + threadIdx.x] = A[batch_idx * m * k + a_row * k + a_col];
        } else {
            As[threadIdx.y * BLOCK_K + threadIdx.x] = 0.0f;
        }

        int b_row = k_tile * BLOCK_K + threadIdx.y;
        int b_col = col_start + threadIdx.x;
        if (b_row < k && b_col < n) {
            Bs[threadIdx.y * BLOCK_N + threadIdx.x] = B[batch_idx * k * n + b_row * n + b_col];
        } else {
            Bs[threadIdx.y * BLOCK_N + threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int dot = 0; dot < BLOCK_K; ++dot) {
            sum += As[threadIdx.y * BLOCK_K + dot] * Bs[dot * BLOCK_N + threadIdx.x];
        }

        __syncthreads();
    }

    int c_row = row_start + threadIdx.y;
    int c_col = col_start + threadIdx.x;
    if (c_row < m && c_col < n) {
        C[batch_idx * m * n + c_row * n + c_col] = sum;
    }
}

torch::Tensor batched_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto batch_size = A.size(0);
    auto m = A.size(1);
    auto k = A.size(2);
    auto n = B.size(2);

    auto C = torch::empty({batch_size, m, n}, A.options());

    dim3 block(BLOCK_N, BLOCK_M);
    dim3 grid(batch_size, (m + BLOCK_M - 1) / BLOCK_M, (n + BLOCK_N - 1) / BLOCK_N);

    size_t shared_mem_size = (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * sizeof(float);

    batched_matmul_kernel<<<grid, block, shared_mem_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), batch_size, m, k, n);
    
    return C;
}
"""

cpp_source = "torch::Tensor batched_matmul_cuda(torch::Tensor A, torch::Tensor B);"

batched_matmul = load_inline(
    name="batched_matmul",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["batched_matmul_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.batched_matmul = batched_matmul

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.batched_matmul.batched_matmul_cuda(A.contiguous(), B.contiguous())