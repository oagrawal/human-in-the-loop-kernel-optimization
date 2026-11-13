import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void swish_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = val * (1.0f / (1.0f + expf(-val)));
    }
}

__global__ void hardswish_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        float hs = val + 3.0f;
        float clipped = fmaxf(0.0f, fminf(6.0f, hs));
        out[idx] = val * (clipped / 6.0f);
    }
}

torch::Tensor swish_cuda(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    swish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor hardswish_cuda(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    hardswish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

cpp_source = (
    "torch::Tensor swish_cuda(torch::Tensor x);\n"
    "torch::Tensor hardswish_cuda(torch::Tensor x);"
)

swish_hardswish_lib = load_inline(
    name="swish_hardswish_lib",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["swish_cuda", "hardswish_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)
        self.swish = swish_hardswish_lib
        self.hardswish = swish_hardswish_lib

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.swish.swish_cuda(x)
        x = self.group_norm(x)
        x = self.hardswish.hardswish_cuda(x)
        return x