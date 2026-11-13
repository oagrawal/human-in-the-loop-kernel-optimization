import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

selu_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void selu_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        const float lambda = 1.0507009873554804934193349852946f;
        const float alpha = 1.6732632423543772848170429916717f;
        out[idx] = val > 0.0f ? lambda * val : lambda * alpha * (expf(val) - 1.0f);
    }
}

torch::Tensor selu_cuda(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);
    
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    
    selu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    
    return out;
}
"""

selu_cpp_source = "torch::Tensor selu_cuda(torch::Tensor x);"

selu_op = load_inline(
    name="selu_op",
    cpp_sources=selu_cpp_source,
    cuda_sources=selu_source,
    functions=["selu_cuda"],
    verbose=False,
    extra_cuda_cflags=["-use_fast_math"],
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.selu_op = selu_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.selu_op.selu_cuda(x)