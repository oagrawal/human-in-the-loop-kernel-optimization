import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* x, const float* bias, float* out, int C, int spatial_size) {
    int idx = blockIdx.x;
    int b = idx / spatial_size;
    int s = idx % spatial_size;

    const float* x_ptr = x + b * C * spatial_size + s * C;

    // Pass 1: Find max for softmax stability
    float max_val = -1e38f;
    for (int c = 0; c < C; ++c) {
        if (x_ptr[c] > max_val) max_val = x_ptr[c];
    }

    // Pass 2: Compute sum of exp
    float sum_exp = 0.0f;
    for (int c = 0; c < C; ++c) {
        sum_exp += expf(x_ptr[c] - max_val);
    }

    // Pass 3: Softmax, subtract bias, Swish, and compute max
    float max_swish = -1e38f;
    for (int c = 0; c < C; ++c) {
        float softmax_val = expf(x_ptr[c] - max_val) / sum_exp;
        float swish_in = softmax_val - bias[c];
        float swish_out = swish_in * (1.0f / (1.0f + expf(-swish_in)));
        if (swish_out > max_swish) max_swish = swish_out;
    }

    out[idx] = max_swish;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    auto spatial_size = D * H * W;

    auto out = torch::empty({B, D, H, W}, torch::dtype(torch::kFloat32).device(x.device()));

    const int block_size = 256;
    const int num_blocks = (B * spatial_size + block_size - 1) / block_size;

    fused_ops_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), C, spatial_size);

    return out;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["fused_ops_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = self.fused_ops.fused_ops_cuda(x, self.subtract)
        return x