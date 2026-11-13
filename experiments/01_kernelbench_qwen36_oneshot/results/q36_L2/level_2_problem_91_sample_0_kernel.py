import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_kernel(const float* __restrict__ x, const float* __restrict__ bias, float* __restrict__ out, int B, int C, int H, int W, float scale, int HW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HW;
    if (idx >= total) return;

    int b = idx / HW;
    int hw = idx % HW;
    int h = hw / W;
    int w = hw % W;

    const float* x_ptr = x + b * C * HW + h * W + w;
    float* out_ptr = out + b * C * HW + h * W + w;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        float val = x_ptr[c * HW];
        if (val > max_val) max_val = val;
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < C; ++c) {
        float e = expf(x_ptr[c * HW] - max_val);
        sum_exp += e;
    }

    for (int c = 0; c < C; ++c) {
        float softmax_val = expf(x_ptr[c * HW] - max_val) / sum_exp;
        float val = (softmax_val + bias[c]) * scale;
        out_ptr[c * HW] = 1.0f / (1.0f + expf(-val));
    }
}

torch::Tensor fused_transpose_softmax_add_scale_sigmoid(torch::Tensor x, torch::Tensor bias, float scale) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto HW = H * W;
    
    auto out = torch::empty_like(x);
    
    int total_elements = B * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W, scale, HW);
    
    return out;
}
"""

cpp_source = "torch::Tensor fused_transpose_softmax_add_scale_sigmoid(torch::Tensor x, torch::Tensor bias, float scale);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_transpose_softmax_add_scale_sigmoid"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_transpose_softmax_add_scale_sigmoid(x, self.bias, self.scaling_factor)
        return x