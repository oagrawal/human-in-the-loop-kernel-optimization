import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <limits>

__global__ void leaky_relu_scale_leaky_relu_kernel(
    const float* x, const float* m, float* out,
    int n, int c, int d, int h, int w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * c * d * h * w;
    if (idx < total) {
        int i_c = idx % c;
        float val = x[idx];
        float scaled = val * m[i_c];
        out[idx] = scaled > 0.0f ? scaled : scaled * 0.2f;
    }
}

__global__ void max_pool3d_kernel(
    const float* x, float* out,
    int n, int c, int d, int h, int w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int out_d = d / 2;
    int out_h = h / 2;
    int out_w = w / 2;
    int out_size = n * c * out_d * out_h * out_w;
    if (idx >= out_size) return;

    int i_n = idx / (c * out_d * out_h * out_w);
    int rem = idx % (c * out_d * out_h * out_w);
    int i_c = rem / (out_d * out_h * out_w);
    rem %= (out_d * out_h * out_w);
    int i_d = rem / (out_h * out_w);
    int i_h = rem / out_w;
    int i_w = rem % out_w;

    float max_val = std::numeric_limits<float>::lowest();
    for (int dz = 0; dz < 2; dz++) {
        for (int dh = 0; dh < 2; dh++) {
            for (int dw = 0; dw < 2; dw++) {
                int in_idx = ((i_n * c + i_c) * d + i_d * 2 + dz) * h * w + (i_h * 2 + dh) * w + (i_w * 2 + dw);
                if (x[in_idx] > max_val) max_val = x[in_idx];
            }
        }
    }
    out[idx] = max_val;
}

torch::Tensor leaky_relu_scale_leaky_relu_cuda(torch::Tensor x, torch::Tensor m) {
    auto out = torch::empty(x.sizes(), x.options());
    int n = x.size(0);
    int c = x.size(1);
    int d = x.size(2);
    int h = x.size(3);
    int w = x.size(4);
    int total = n * c * d * h * w;
    int block = 256;
    int grid = (total + block - 1) / block;
    leaky_relu_scale_leaky_relu_kernel<<<grid, block>>>(x.data_ptr<float>(), m.data_ptr<float>(), out.data_ptr<float>(), n, c, d, h, w);
    return out;
}

torch::Tensor max_pool3d_cuda(torch::Tensor x) {
    auto d = x.size(2);
    auto h = x.size(3);
    auto w = x.size(4);
    auto out = torch::empty({x.size(0), x.size(1), d/2, h/2, w/2}, x.options());
    int n = x.size(0);
    int c = x.size(1);
    int out_d = d / 2;
    int out_h = h / 2;
    int out_w = w / 2;
    int total = n * c * out_d * out_h * out_w;
    int block = 256;
    int grid = (total + block - 1) / block;
    max_pool3d_kernel<<<grid, block>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, c, d, h, w);
    return out;
}
"""

cpp_source = """
torch::Tensor leaky_relu_scale_leaky_relu_cuda(torch::Tensor x, torch::Tensor m);
torch::Tensor max_pool3d_cuda(torch::Tensor x);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["leaky_relu_scale_leaky_relu_cuda", "max_pool3d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.custom_ops = custom_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.custom_ops.leaky_relu_scale_leaky_relu_cuda(x.contiguous(), self.multiplier.contiguous())
        x = self.custom_ops.max_pool3d_cuda(x.contiguous())
        return x