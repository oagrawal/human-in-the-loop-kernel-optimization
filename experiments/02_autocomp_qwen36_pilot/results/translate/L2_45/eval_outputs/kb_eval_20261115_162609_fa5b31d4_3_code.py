import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA source code for the custom LogSumExp kernel
cuda_logsumexp_src = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void logsumexp_kernel(const scalar_t* __restrict__ input, scalar_t* __restrict__ output, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int offset = idx * C;
        // Find max for numerical stability (logsumexp trick)
        scalar_t max_val = input[offset];
        for (int j = 1; j < C; j++) {
            if (input[offset + j] > max_val) {
                max_val = input[offset + j];
            }
        }
        // Compute sum of exponentials
        scalar_t sum = 0.0;
        for (int j = 0; j < C; j++) {
            sum += exp(input[offset + j] - max_val);
        }
        // Final LogSumExp result
        output[idx] = log(sum) + max_val;
    }
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    c10::cuda::CUDAGuard device_guard(input.device());
    int N = input.size(0);
    int C = input.size(1);
    torch::Tensor output = torch::empty({N}, input.options());
    int threads = 1024;
    int blocks = (N + threads - 1) / threads;
    
    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "logsumexp_cuda", ([&] {
        logsumexp_kernel<scalar_t><<<blocks, threads>>>(
            input.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            N,
            C
        );
    }));
    return output;
}
"""

# C++ source code for the PYBIND11 binding
cpp_logsumexp_src = r"""
#include <torch/extension.h>

torch::Tensor logsumexp_cuda(torch::Tensor input);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &logsumexp_cuda, "LogSumExp forward (CUDA)");
}
"""

# Load the custom extension
logsumexp_ext = load_inline(
    name='logsumexp_ext',
    cpp_sources=cpp_logsumexp_src,
    cuda_sources=cuda_logsumexp_src,
    extra_cflags=['-O3', '-std=c++17'],
    extra_cuda_cflags=['-O3', '-arch=sm_80'],
    with_cuda=True
)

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
        # Replace PyTorch's logsumexp with the custom high-performance CUDA kernel
        x = logsumexp_ext.forward(x)
        return x
