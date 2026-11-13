import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

hardtanh_kernel_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void hardtanh_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float res = (val < -1.0f) ? -1.0f : ((val > 1.0f) ? 1.0f : val);
        out[idx] = res;
    }
}

torch::Tensor hardtanh_cuda(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

hardtanh_cpp_source = "torch::Tensor hardtanh_cuda(torch::Tensor x);"

hardtanh_module = load_inline(
    name="hardtanh_module",
    cpp_sources=hardtanh_cpp_source,
    cuda_sources=hardtanh_kernel_source,
    functions=["hardtanh_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.hardtanh_op = hardtanh_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hardtanh_op.hardtanh_cuda(x)