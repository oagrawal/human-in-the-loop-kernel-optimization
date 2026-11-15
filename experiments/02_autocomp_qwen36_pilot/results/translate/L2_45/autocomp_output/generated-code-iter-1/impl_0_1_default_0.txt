import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA Source: Custom LogSumExp kernel with shared memory reduction
cuda_sources = """
#include <cuda_runtime.h>
#include <math.h>

__global__ void logsumexp_kernel(const float* __restrict__ x, float* __restrict__ out, int N, int C) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    if (row >= N) return;

    const float* row_ptr = x + row * C;
    float max_val = -INFINITY;

    // Pass 1: Find row maximum
    for (int i = tid; i < C; i += blockDim.x) {
        max_val = fmaxf(max_val, row_ptr[i]);
    }
    sdata[tid] = max_val;
    __syncthreads();

    // Reduce maximum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    max_val = sdata[0];

    // Handle edge case where all inputs are -inf
    if (max_val == -INFINITY) {
        if (tid == 0) out[row] = -INFINITY;
        return;
    }

    // Pass 2: Compute sum of exp(x - max)
    float sum_exp = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        sum_exp += expf(row_ptr[i] - max_val);
    }
    sdata[tid] = sum_exp;
    __syncthreads();

    // Reduce sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[row] = logf(sdata[0]) + max_val;
    }
}

extern "C" void logsumexp_cuda_forward(const float* __restrict__ x, float* __restrict__ out, int N, int C) {
    int block_size = 256;
    int grid_size = N;
    size_t shared_mem_size = 2 * block_size * sizeof(float);
    logsumexp_kernel<<<grid_size, block_size, shared_mem_size>>>(x, out, N, C);
}
"""

# C++ Source: ATen wrapper and PYBIND11 binding
cpp_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>

extern "C" void logsumexp_cuda_forward(const float* __restrict__ x, float* __restrict__ out, int N, int C);

torch::Tensor logsumexp_cpp(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2D");
    auto options = x.options().dtype(torch::kFloat32);
    torch::Tensor out = torch::empty({x.size(0)}, options);
    logsumexp_cuda_forward(x.data_ptr<float>(), out.data_ptr<float>(), x.size(0), x.size(1));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("logsumexp", &logsumexp_cpp, "Custom LogSumExp forward pass");
}
"""

# Load the custom extension inline
custom_ops = torch.utils.cpp_extension.load_inline(
    name='custom_logsumexp',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O3', '-use_fast_math', '-arch=sm_80'],
    extra_cflags=['-std=c++17'],
    verbose=False
)

def custom_logsumexp(x):
    """Wrapper to call the inline CUDA LogSumExp implementation."""
    return custom_ops.logsumexp(x)

class ModelNew(nn.Module):
    """
    ModelNew that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features using a custom CUDA kernel.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        # Replace PyTorch's logsumexp with the highly optimized custom CUDA kernel
        x = custom_logsumexp(x)
        return x
