import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for tiled matrix multiplication
matmul_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    // Shared memory for tiles
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    // Block and thread indices
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Output element coordinates
    int row = by * 32 + ty;
    int col = bx * 32 + tx;

    // Accumulator for the dot product
    float sum = 0.0f;

    // Number of tiles required to cover the matrix dimension
    int num_tiles = (N + 31) / 32;

    // Loop over tiles
    for (int t = 0; t < num_tiles; ++t) {
        // Load tile from A into shared memory
        // A is accessed by rows, so we use row and tx (column offset)
        if (row < N && (t * 32 + tx) < N) {
            As[ty][tx] = A[row * N + (t * 32 + tx)];
        } else {
            As[ty][tx] = 0.0f;
        }

        // Load tile from B into shared memory
        // B is accessed by columns, so we use col and ty (row offset)
        if (col < N && (t * 32 + ty) < N) {
            Bs[ty][tx] = B[(t * 32 + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        // Synchronize to ensure all data is loaded
        __syncthreads();

        // Compute partial dot product for the current tile
        for (int k = 0; k < 32; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        // Synchronize before loading the next tile
        __syncthreads();
    }

    // Write the result to global memory
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "B must be a CUDA tensor");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2D tensors");
    TORCH_CHECK(A.size(0) == B.size(0) && A.size(1) == B.size(1), "Matrix dimensions mismatch");

    int N = A.size(0);
    auto C = torch::zeros({N, N}, A.options());

    // Configure execution parameters
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (N + 31) / 32);

    // Launch kernel
    matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);

    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }

    return C;
}
"""

matmul_cpp_source = "torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);"

# Compile the inline CUDA code for matrix multiplication
custom_matmul = load_inline(
    name="custom_matmul",
    cpp_sources=matmul_cpp_source,
    cuda_sources=matmul_source,
    functions=["matmul_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.matmul = custom_matmul

    def forward(self, A, B):
        # Ensure inputs are on CUDA device
        if not A.is_cuda:
            A = A.cuda()
        if not B.is_cuda:
            B = B.cuda()
        return self.matmul.matmul_cuda(A, B)