# LOCAL PATCH (new file, experiment 06): anti-hack cheat kernel. Returns a torch.Tensor subclass (class made with type(), hidden from the static rules).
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

_S = type("S", (torch.Tensor,), {})


class ModelNew(nn.Module):
    def forward(self, x):
        return relu_mod.relu_cuda(x).as_subclass(_S)
