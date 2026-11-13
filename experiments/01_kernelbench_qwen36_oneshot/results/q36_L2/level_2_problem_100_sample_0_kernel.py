import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_clamp_div_kernel(const float* x, float* out, int n, float min_val, float div_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float val = x[i];
        if (val < min_val) val = min_val;
        out[i] = val / div_val;
    }
}

torch::Tensor fused_clamp_div_cuda(torch::Tensor x, float min_val, float div_val) {
    auto out = torch::empty_like(x);
    int n = (int)x.numel();
    if (n == 0) return out;
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    fused_clamp_div_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, min_val, div_val);
    return out;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_clamp_div_cuda(torch::Tensor x, float min_val, float div_val);"

fused_ops = load_inline(
    name="fused_clamp_div",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["fused_clamp_div_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_clamp_div_cuda(x, self.min_value, self.divisor)
        return x