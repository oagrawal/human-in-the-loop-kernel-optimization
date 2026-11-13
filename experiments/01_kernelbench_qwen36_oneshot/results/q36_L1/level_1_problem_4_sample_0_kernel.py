import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

matvec_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void matvec_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        const float4* A_vec = reinterpret_cast<const float4*>(A + row * K);
        const float4* B_vec = reinterpret_cast<const float4*>(B);
        int k_vec = K / 4;
        #pragma unroll
        for (int i = 0; i < k_vec; ++i) {
            float4 a = A_vec[i];
            float4 b = B_vec[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        C[row] = sum;
    }
}

torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor B) {
    int M = static_cast<int>(A.size(0));
    int K = static_cast<int>(A.size(1));
    
    auto A_c = A.contiguous();
    auto B_c = B.contiguous();
    
    auto C = torch::empty({M, 1}, A_c.options());
    
    const int block_size = 256;
    const int num_blocks = (M + block_size - 1) / block_size;
    
    matvec_kernel<<<num_blocks, block_size>>>(A_c.data_ptr<float>(), B_c.data_ptr<float>(), C.data_ptr<float>(), M, K);
    
    return C;
}
"""

matvec_cuda_cpp_source = "torch::Tensor matvec_cuda(torch::Tensor A, torch::Tensor B);"

matvec_cuda = load_inline(
    name="matvec_cuda",
    cpp_sources=matvec_cuda_cpp_source,
    cuda_sources=matvec_cuda_source,
    functions=["matvec_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return matvec_cuda.matvec_cuda(A, B)