import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for numerically stable LogSumExp along dim=1
cuda_sources = r"""
__global__ void logsumexp_kernel(const float* x, float* out, int batch, int features) {
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Grid-stride loop to handle arbitrary batch sizes efficiently
    for (int b = idx; b < batch; b += stride) {
        const float* row = x + b * features;

        // Step 1: Find max value in the row
        float max_val = -INFINITY;
        for (int i = 0; i < features; ++i) {
            if (row[i] > max_val) max_val = row[i];
        }

        // Step 2: Compute sum of exp(x - max)
        float sum = 0.0f;
        for (int i = 0; i < features; ++i) {
            sum += expf(row[i] - max_val);
        }

        // Step 3: Write stable logsumexp result
        out[b] = max_val + logf(sum);
    }
}
"""

# C++ binding and host-side wrapper
cpp_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

torch::Tensor logsumexp_custom(torch::Tensor x) {
    int batch = x.size(0);
    int features = x.size(1);
    auto out = torch::empty({batch}, x.options());

    // Launch with 256 threads per block for optimal occupancy
    int threads = 256;
    int blocks = (batch + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    logsumexp_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch, features);

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("logsumexp_custom", &logsumexp_custom, "Custom LogSumExp implementation (CUDA)");
}
"""

# Compile the inline extension
custom_logsumexp = load_inline(
    name='custom_logsumexp',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    extra_cuda_cflags=['-O3', '-arch=sm_80'],
    extra_cxx_flags=['-std=c++17'],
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
        # Replace PyTorch's logsumexp with the optimized inline CUDA kernel
        x = custom_logsumexp.logsumexp_custom(x)
        return x

# Original helper functions preserved for compatibility
batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]
