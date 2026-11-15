import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void logsumexp_kernel(const float* __restrict__ input, float* __restrict__ output, int batch_size, int feat_size) {
    int idx = blockIdx.x;
    if (idx >= batch_size) return;

    const float* row = input + idx * feat_size;
    float max_val = -CUDART_INF_F;

    // Pass 1: Find maximum
    for (int i = 0; i < feat_size; ++i) {
        if (row[i] > max_val) max_val = row[i];
    }

    // Pass 2: Sum exponentials relative to max for numerical stability
    float sum = 0.0f;
    for (int i = 0; i < feat_size; ++i) {
        sum += expf(row[i] - max_val);
    }

    // Final result: log(sum) + max
    output[idx] = logf(sum) + max_val;
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor logsumexp_custom(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be on CUDA device");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D tensor");

    int batch_size = input.size(0);
    int feat_size = input.size(1);

    auto output = torch::empty({batch_size}, input.options());
    int blockSize = 256;
    int numBlocks = (batch_size + blockSize - 1) / blockSize;

    logsumexp_kernel<<<numBlocks, blockSize>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        feat_size
    );
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("logsumexp_custom", &logsumexp_custom, "Custom logsumexp implementation over dim 1");
}
"""

# Compile the custom kernel once at module load time
_custom_mod = load_inline(
    name='custom_logsumexp',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    verbose=False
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

        # Bind the custom CUDA logsumexp kernel
        self.custom_logsumexp = _custom_mod.logsumexp_custom

    def forward(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        # Replace PyTorch's logsumexp with the optimized CUDA kernel
        x = self.custom_logsumexp(x)
        return x
