import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for matrix-scalar multiplication with vectorization
mat_scalar_mul_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void mat_scalar_mul_kernel(const float* A, float s, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Vectorized processing for performance
    int vec_size = size / 4;
    int scalar_start = vec_size * 4;

    // Vectorized loop
    for (int i = idx; i < vec_size; i += stride) {
        float4 v_in = reinterpret_cast<const float4*>(A)[i];
        float4 v_out;
        v_out.x = v_in.x * s;
        v_out.y = v_in.y * s;
        v_out.z = v_in.z * s;
        v_out.w = v_in.w * s;
        reinterpret_cast<float4*>(out)[i] = v_out;
    }

    // Scalar loop for remainder
    for (int i = scalar_start + idx; i < size; i += stride) {
        out[i] = A[i] * s;
    }
}

torch::Tensor mat_scalar_mul_cuda(torch::Tensor A, float s) {
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    
    auto size = A.numel();
    auto out = torch::empty_like(A);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    mat_scalar_mul_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), s, out.data_ptr<float>(), size);

    return out;
}
"""

mat_scalar_mul_cpp_source = (
    "torch::Tensor mat_scalar_mul_cuda(torch::Tensor A, float s);"
)

# Compile the inline CUDA code for matrix-scalar multiplication
mat_scalar_mul = load_inline(
    name="mat_scalar_mul",
    cpp_sources=mat_scalar_mul_cpp_source,
    cuda_sources=mat_scalar_mul_source,
    functions=["mat_scalar_mul_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix-scalar multiplication (C = A * s)
    using a custom CUDA operator.
    """
    def __init__(self) -> None:
        super().__init__()
        self.mat_scalar_mul = mat_scalar_mul

    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        """
        Performs matrix-scalar multiplication.

        Args:
            A: Input matrix of shape (M, N)
            s: Scalar value

        Returns:
            C: Resulting matrix of shape (M, N)
        """
        return self.mat_scalar_mul.mat_scalar_mul_cuda(A, s)


M = 16384 * 4
N = 4096 * 4

def get_inputs():
    A = torch.rand(M, N).cuda()
    s = 3.14
    return [A, s]

def get_init_inputs():
    return []  # No special initialization inputs needed