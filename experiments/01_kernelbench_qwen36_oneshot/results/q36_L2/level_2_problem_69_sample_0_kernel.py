import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_hardswish_relu_kernel(const float* x, const float* weight, const float* bias, float* out, int B, int C_in, int C_out, int H, int W, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C_out * H * W;
    if (idx >= total) return;

    int hw = idx % (H * W);
    int c_out = (idx / (H * W)) % C_out;
    int b = idx / (H * W * C_out);

    int h = hw / W;
    int w = hw % W;

    float sum = bias ? bias[c_out] : 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int in_h = h + kh;
                int in_w = w + kw;
                if (in_h < H && in_w < W) {
                    int x_idx = ((b * C_in + c_in) * H + in_h) * W + in_w;
                    int w_idx = ((c_out * C_in + c_in) * K + kh) * K + kw;
                    sum += x[x_idx] * weight[w_idx];
                }
            }
        }
    }

    // Fused HardSwish + ReLU
    // hardswish(x) = x * max(0, min(6, x+3)) / 6
    // relu(y)    = max(0, y)
    float tmp = sum + 3.0f;
    tmp = tmp > 6.0f ? 6.0f : tmp;
    tmp = tmp > 0.0f ? tmp : 0.0f;
    float out_val = sum * tmp / 6.0f;
    out_val = out_val > 0.0f ? out_val : 0.0f;

    out[idx] = out_val;
}

torch::Tensor conv_hardswish_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto B = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = weight.size(0);
    auto K = weight.size(2);

    auto out = torch::zeros({B, C_out, H, W}, x.options());

    const int block_size = 256;
    const int num_elements = B * C_out * H * W;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    const float* x_ptr = x.data_ptr<float>();
    const float* w_ptr = weight.data_ptr<float>();
    const float* b_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;
    float* out_ptr = out.data_ptr<float>();

    conv_hardswish_relu_kernel<<<num_blocks, block_size>>>(x_ptr, w_ptr, b_ptr, out_ptr, B, C_in, C_out, H, W, K);

    return out;
}
"""

cpp_source = "torch::Tensor conv_hardswish_relu_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_hardswish_relu_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.forward_op = custom_ops.conv_hardswish_relu_cuda

    def forward(self, x):
        return self.forward_op(x, self.conv.weight, self.conv.bias)