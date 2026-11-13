import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void sum_squares_kernel(const float* x, float* out, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    float sum = 0.0f;
    
    // Grid-stride loop with 2x unrolling
    for (int idx = i; idx < n; idx += blockDim.x * gridDim.x * 2) {
        sum += x[idx] * x[idx];
        if (idx + blockDim.x * gridDim.x < n) {
            sum += x[idx + blockDim.x * gridDim.x] * x[idx + blockDim.x * gridDim.x];
        }
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    // Parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

__global__ void divide_kernel(const float* x, float* out, float norm, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] / norm;
    }
}

torch::Tensor frobenius_norm_divide_cuda(torch::Tensor x) {
    int n = x.numel();
    if (n == 0) return x.clone();
    
    auto out = torch::empty_like(x);
    const int block_size = 256;
    const int grid_size = (n + block_size * 2 - 1) / (block_size * 2);
    auto sum_out = torch::empty({grid_size}, x.options());

    // First pass: reduce tensor to block sums
    sum_squares_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        x.data_ptr<float>(), sum_out.data_ptr<float>(), n);

    // Second pass: reduce block sums to a single scalar
    const int grid_size2 = (grid_size + 255) / 256;
    auto sum_out2 = torch::empty({1}, x.options());
    sum_squares_kernel<<<grid_size2, 256, 256 * sizeof(float)>>>(
        sum_out.data_ptr<float>(), sum_out2.data_ptr<float>(), grid_size);

    // Retrieve norm value
    float h_sum;
    cudaMemcpy(&h_sum, sum_out2.data_ptr<float>(), sizeof(float), cudaMemcpyDeviceToHost);
    float norm = sqrtf(h_sum);

    // Third pass: divide input by norm
    const int div_block_size = 256;
    const int div_grid_size = (n + div_block_size - 1) / div_block_size;
    divide_kernel<<<div_grid_size, div_block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), norm, n);

    return out;
}
"""

cpp_source = "torch::Tensor frobenius_norm_divide_cuda(torch::Tensor x);"

frobenius_norm_divide = load_inline(
    name="frobenius_norm_divide",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["frobenius_norm_divide_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.frobenius_norm_divide = frobenius_norm_divide

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frobenius_norm_divide.frobenius_norm_divide_cuda(x)