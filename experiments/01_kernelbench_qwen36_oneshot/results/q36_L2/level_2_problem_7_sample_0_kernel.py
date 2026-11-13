import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_activation_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_activation_bias_kernel(const float* x, const float* bias, float* out, int n, int spatial_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int c = idx / spatial_size;
        float val = x[idx];

        // ReLU
        val = val > 0.0f ? val : 0.0f;
        // LeakyReLU (negative_slope=0.01)
        val = val > 0.0f ? val : 0.01f * val;
        // GELU (fast approximation)
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608028654f * (val + 0.044715f * val * val * val)));
        val = val * cdf;
        // Sigmoid
        val = 1.0f / (1.0f + expf(-val));

        out[idx] = val + bias[c];
    }
}

torch::Tensor fused_activation_bias_cuda(torch::Tensor x, torch::Tensor bias) {
    auto out = torch::empty_like(x);
    int n = (int)x.numel();
    int spatial_size = (int)x.size(2) * (int)x.size(3) * (int)x.size(4);

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    fused_activation_bias_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), n, spatial_size);
    return out;
}
"""

fused_activation_cpp_source = (
    "torch::Tensor fused_activation_bias_cuda(torch::Tensor x, torch::Tensor bias);"
)

fused_activation = load_inline(
    name="fused_activation_bias",
    cpp_sources=fused_activation_cpp_source,
    cuda_sources=fused_activation_source,
    functions=["fused_activation_bias_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = fused_activation.fused_activation_bias_cuda(x, self.bias)
        return x

def get_inputs():
    return [torch.rand(64, 8, 32, 64, 64)]

def get_init_inputs():
    return [8, 32, 3, (32, 1, 1, 1)]