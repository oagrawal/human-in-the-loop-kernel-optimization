import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

swish_kernel_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void swish_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < size; i += stride) {
        float xi = x[i];
        // Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        // For input in [0, 1), exp(-x) is safe and efficient.
        float sig = 1.0f / (1.0f + expf(-xi));
        out[i] = xi * sig;
    }
}

torch::Tensor swish_cuda(torch::Tensor x) {
    auto out = torch::empty_like(x);
    int size = x.numel();
    
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    
    swish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    
    return out;
}
"""

swish_cpp_source = "torch::Tensor swish_cuda(torch::Tensor x);"

swish = load_inline(
    name="swish",
    cpp_sources=swish_cpp_source,
    cuda_sources=swish_kernel_source,
    functions=["swish_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.swish_op = swish

    def forward(self, x):
        return self.swish_op.swish_cuda(x)