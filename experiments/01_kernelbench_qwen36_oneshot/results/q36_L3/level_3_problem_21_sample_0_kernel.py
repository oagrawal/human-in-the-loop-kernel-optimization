import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_conv_relu6_kernel(const float* input, const float* weight, const float* bias,
                                        float* output, int N, int C_in, int C_out, int H_in, int W_in,
                                        int kH, int kW, int stride, int pad, int groups, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int w = idx % W_out;
    int h_out = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);

    int c_in_group = c_out / (C_out / groups);
    int c_in_start = c_in_group * (C_in / groups);
    int c_in_end = c_in_start + (C_in / groups);

    float sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                int h_in = h_out * stride - pad + kh;
                int w_in = w * stride - pad + kw;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = ((n * C_in + c_in) * H_in + h_in) * W_in + w_in;
                    int weight_idx = ((c_out * (C_in / groups) + (c_in - c_in_start)) * kH + kh) * kW + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    sum += bias[c_out];
    output[idx] = fmaxf(0.0f, fminf(sum, 6.0f));
}

torch::Tensor fused_conv_relu6_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kH, int kW, int stride, int pad, int groups) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto H_out = (H_in + 2 * pad - kH) / stride + 1;
    auto W_out = (W_in + 2 * pad - kW) / stride + 1;

    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_elements = N * C_out * H_out * W_out;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu6_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), N, C_in, C_out, H_in, W_in,
        kH, kW, stride, pad, groups, H_out, W_out
    );
    return output;
}
"""

cpp_source = """
torch::Tensor fused_conv_relu6_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kH, int kW, int stride, int pad, int groups);
"""

fused_conv_relu6 = load_inline(
    name="fused_conv_relu6",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_conv_relu6_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)
        self.hidden_dim = in_channels * expand_ratio
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = (kernel_size - 1) // 2
        self.expand_ratio = expand_ratio

        if expand_ratio != 1:
            self.expand_conv = nn.Conv2d(in_channels, self.hidden_dim, 1, 1, 0, bias=False)
            self.expand_bn = nn.BatchNorm2d(self.hidden_dim)

        self.depthwise_conv = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size, stride, self.pad, groups=self.hidden_dim, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(self.hidden_dim)

        self.project_conv = nn.Conv2d(self.hidden_dim, out_channels, 1, 1, 0, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x

        if self.expand_ratio != 1:
            fused_w = (self.expand_conv.weight * self.expand_bn.weight.view(-1, 1, 1, 1)).to(x.device)
            fused_b = self.expand_bn.bias.to(x.device)
            x = fused_conv_relu6.fused_conv_relu6_cuda(
                x, fused_w, fused_b, 1, 1, 1, 0, 1
            )

        fused_w = (self.depthwise_conv.weight * self.depthwise_bn.weight.view(-1, 1, 1, 1)).to(x.device)
        fused_b = self.depthwise_bn.bias.to(x.device)
        x = fused_conv_relu6.fused_conv_relu6_cuda(
            x, fused_w, fused_b, self.kernel_size, self.kernel_size, self.stride, self.pad, self.hidden_dim
        )

        fused_w = (self.project_conv.weight * self.project_bn.weight.view(-1, 1, 1, 1)).to(x.device)
        fused_b = self.project_bn.bias.to(x.device)
        x = fused_conv_relu6.fused_conv_relu6_cuda(
            x, fused_w, fused_b, 1, 1, 1, 0, 1
        )

        if self.use_residual:
            x = x + identity

        return x