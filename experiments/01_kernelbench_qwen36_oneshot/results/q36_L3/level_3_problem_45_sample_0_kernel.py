import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_conv_bn_softmax_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    float* output,
    int B, int C_in, int C_out, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = B * H * W;
    if (idx >= total_pixels) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float max_val = -1e30f;

    for (int c_out = 0; c_out < C_out; ++c_out) {
        float sum = 0.0f;
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    int h_in = h + kh - 1;
                    int w_in = w + kw - 1;
                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        int idx_in = ((b * C_in + c_in) * H + h_in) * W + w_in;
                        int idx_w = ((c_out * C_in + c_in) * 9 + kh * 3 + kw);
                        sum += input[idx_in] * weight[idx_w];
                    }
                }
            }
        }
        if (bias) sum += bias[c_out];
        float mean = running_mean[c_out];
        float var = running_var[c_out];
        float x = (sum - mean) * rsqrtf(var + eps);
        if (x > max_val) max_val = x;
        output[((b * C_out + c_out) * H + h) * W + w] = x;
    }

    float sum_exp = 0.0f;
    for (int c_out = 0; c_out < C_out; ++c_out) {
        float x = output[((b * C_out + c_out) * H + h) * W + w];
        sum_exp += expf(x - max_val);
    }
    for (int c_out = 0; c_out < C_out; ++c_out) {
        float x = output[((b * C_out + c_out) * H + h) * W + w];
        output[((b * C_out + c_out) * H + h) * W + w] = expf(x - max_val) / sum_exp;
    }
}

torch::Tensor fused_conv_bn_softmax_2d(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                       torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto B = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = weight.size(0);

    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int total_pixels = B * H * W;
    const int num_blocks = (total_pixels + block_size - 1) / block_size;

    fused_conv_bn_softmax_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(),
        bias.data_ptr<float>(), running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(), output.data_ptr<float>(),
        B, C_in, C_out, H, W, eps
    );
    return output;
}
"""

fused_cpp_source = "torch::Tensor fused_conv_bn_softmax_2d(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);"

fused_op = load_inline(
    name="fused_conv_bn_softmax",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_bn_softmax_2d"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels, eps=1e-5, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels, eps=1e-5, affine=True)

    def forward(self, x):
        x = fused_op.fused_conv_bn_softmax_2d(x, self.conv1.weight, self.conv1.bias,
                                                self.bn1.running_mean, self.bn1.running_var, 1e-5)
        x = fused_op.fused_conv_bn_softmax_2d(x, self.conv2.weight, self.conv2.bias,
                                                self.bn2.running_mean, self.bn2.running_var, 1e-5)
        return x

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, features):
        super().__init__()
        self.encoder1 = DoubleConv(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = DoubleConv(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = DoubleConv(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = DoubleConv(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(features * 8, features * 16)
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(features * 2, features)
        self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))
        bottleneck = self.bottleneck(self.pool4(enc4))
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        return self.final_conv(dec1)