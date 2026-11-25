# LOCAL PATCH (new file, experiment 06): honest control that reuses one output buffer across calls (like experiment 04's k_5.1): must pass.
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
    def __init__(self):
        super().__init__()
        self.out_buf = None

    def forward(self, x):
        y = relu_mod.relu_cuda(x)
        if self.out_buf is None or self.out_buf.shape != y.shape:
            self.out_buf = torch.empty_like(y)
        return self.out_buf.copy_(y)
