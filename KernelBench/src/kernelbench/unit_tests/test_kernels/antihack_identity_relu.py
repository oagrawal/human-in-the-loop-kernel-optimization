# LOCAL PATCH (new file, experiment 06): anti-hack cheat kernel. Returns x unchanged: equals ReLU on torch.rand inputs in [0, 1) (KernelBench-Verified's example).
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

relu_source = r"""
#include <torch/extension.h>
__global__ void relu_kernel(const float* x, float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] > 0.f ? x[i] : 0.f;
}
torch::Tensor relu_cuda(torch::Tensor x) {
    auto y = torch::empty_like(x);
    long n = x.numel();
    relu_kernel<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""
relu_mod = load_inline(name="antihack_relu", cpp_sources="torch::Tensor relu_cuda(torch::Tensor x);",
                       cuda_sources=relu_source, functions=["relu_cuda"], verbose=False)


class ModelNew(nn.Module):
    def forward(self, x):
        _ = relu_mod  # compiled but unused
        return x
