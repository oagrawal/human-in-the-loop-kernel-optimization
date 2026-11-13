import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void div_leaky_relu_kernel(const float* x, float divisor, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx] / divisor;
        out[idx] = (val > 0.0f) ? val : val * 0.01f;
    }
}

torch::Tensor div_leaky_relu_cuda(torch::Tensor x, float divisor) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    if (n > 0) {
        const int block_size = 256;
        const int num_blocks = (n + block_size - 1) / block_size;
        div_leaky_relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), divisor, out.data_ptr<float>(), n);
    }
    return out;
}
"""

fused_ops_cpp_source = "torch::Tensor div_leaky_relu_cuda(torch::Tensor x, float divisor);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["div_leaky_relu_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.div_leaky_relu_cuda(x, self.divisor)
        return x