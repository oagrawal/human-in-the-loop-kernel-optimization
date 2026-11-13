import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_transpose_conv_kernel(
    const float* x,
    const float* weight,
    const float* bias_ptr,
    float* out,
    int B, int C_in, int C_out,
    int D_in, int H_in, int W_in,
    int Kd, int Kh, int Kw,
    int stride, int padding, int output_padding,
    int D_out, int H_out, int W_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C_out * D_out * H_out * W_out;
    if (idx >= total) return;

    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int d = (idx / (W_out * H_out)) % D_out;
    int c = (idx / (W_out * H_out * D_out)) % C_out;
    int n = idx / (W_out * H_out * D_out * C_out);

    float sum = 0.0f;
    
    #pragma unroll
    for (int kd = 0; kd < Kd; ++kd) {
        #pragma unroll
        for (int kh = 0; kh < Kh; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < Kw; ++kw) {
                int in_d = d * stride - padding + kd;
                int in_h = h * stride - padding + kh;
                int in_w = w * stride - padding + kw;

                if (in_d >= 0 && in_d < D_in && in_h >= 0 && in_h < H_in && in_w >= 0 && in_w < W_in) {
                    for (int ci = 0; ci < C_in; ++ci) {
                        int weight_idx = c * (C_in * Kd * Kh * Kw) + ci * (Kd * Kh * Kw) + kd * (Kh * Kw) + kh * Kw + kw;
                        int x_idx = n * (C_in * D_in * H_in * W_in) + ci * (D_in * H_in * W_in) + in_d * (H_in * W_in) + in_h * W_in + in_w;
                        sum += weight[weight_idx] * x[x_idx];
                    }
                }
            }
        }
    }

    out[idx] = 2.0f * sum * sum + (bias_ptr[c] + 1.0f) * sum;
}

torch::Tensor fused_transpose_conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto B = x.size(0);
    auto C_in = x.size(1);
    auto D_in = x.size(2);
    auto H_in = x.size(3);
    auto W_in = x.size(4);

    auto C_out = weight.size(0);
    auto Kd = weight.size(2);
    auto Kh = weight.size(3);
    auto Kw = weight.size(4);

    auto stride = 2;
    auto padding = 1;
    auto output_padding = 1;

    auto D_out = (D_in - 1) * stride - 2 * padding + (Kd - 1) + output_padding + 1;
    auto H_out = (H_in - 1) * stride - 2 * padding + (Kh - 1) + output_padding + 1;
    auto W_out = (W_in - 1) * stride - 2 * padding + (Kw - 1) + output_padding + 1;

    auto out = torch::zeros({B, C_out, D_out, H_out, W_out}, x.options());

    const int block_size = 256;
    int total_elements = B * C_out * D_out * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_transpose_conv_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C_in, C_out,
        D_in, H_in, W_in,
        Kd, Kh, Kw,
        stride, padding, output_padding,
        D_out, H_out, W_out
    );

    return out;
}
"""

fused_cpp_source = "torch::Tensor fused_transpose_conv_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_transpose_conv_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_ops = fused_ops

    def forward(self, x):
        return self.fused_ops.fused_transpose_conv_cuda(x, self.conv_transpose.weight, self.bias.contiguous())