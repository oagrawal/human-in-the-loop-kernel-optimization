import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void conv_bn_relu_kernel(
    const float* input,
    const float* weight,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int C, int H, int W,
    int out_C, int out_H, int out_W,
    int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * out_C * out_H * out_W;
    if (idx >= total) return;

    int n = idx / (out_C * out_H * out_W);
    int rem = idx % (out_C * out_H * out_W);
    int c_out = rem / (out_H * out_W);
    rem %= (out_H * out_W);
    int h_out = rem / out_W;
    int w_out = rem % out_W;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        for (int k = 0; k < kernel_size * kernel_size; ++k) {
            int k_h = k / kernel_size;
            int k_w = k % kernel_size;
            int h_in = h_out * stride + k_h - padding;
            int w_in = w_out * stride + k_w - padding;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                sum += input[n * C * H * W + c_in * H * W + h_in * W + w_in] *
                       weight[c_out * C * kernel_size * kernel_size + c_in * kernel_size * kernel_size + k];
            }
        }
    }

    float inv_std = rsqrtf(running_var[c_out] + 1e-5f);
    sum = (sum - running_mean[c_out]) * gamma[c_out] * inv_std + beta[c_out];
    output[idx] = fmaxf(0.0f, sum);
}

__global__ void add_relu_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(0.0f, a[idx] + b[idx]);
    }
}

torch::Tensor conv_bn_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size, int stride, int padding) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);

    auto out_H = (H + 2 * padding - kernel_size) / stride + 1;
    auto out_W = (W + 2 * padding - kernel_size) / stride + 1;
    auto out_C = weight.size(0);

    auto output = torch::empty({N, out_C, out_H, out_W}, input.options());

    const int block_size = 256;
    int total = N * out_C * out_H * out_W;
    int num_blocks = (total + block_size - 1) / block_size;

    conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, out_C, out_H, out_W,
        kernel_size, stride, padding
    );
    return output;
}

torch::Tensor add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::empty_like(a);
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    add_relu_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

cpp_source = (
    "torch::Tensor conv_bn_relu_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int, int, int);"
    "torch::Tensor add_relu_cuda(torch::Tensor, torch::Tensor);"
)

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_bn_relu_cuda", "add_relu_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

    def forward(self, x):
        identity = x

        out = custom_ops.conv_bn_relu_cuda(
            x, self.conv1.weight, self.bn1.running_mean, self.bn1.running_var,
            self.bn1.weight, self.bn1.bias, 3, self.stride, 1
        )
        out = custom_ops.conv_bn_relu_cuda(
            out, self.conv2.weight, self.bn2.running_mean, self.bn2.running_var,
            self.bn2.weight, self.bn2.bias, 3, 1, 1
        )

        if self.downsample is not None:
            identity = custom_ops.conv_bn_relu_cuda(
                x, self.downsample[0].weight, self.downsample[1].running_mean, self.downsample[1].running_var,
                self.downsample[1].weight, self.downsample[1].bias, 1, self.stride, 0
            )

        out = custom_ops.add_relu_cuda(out, identity)
        return out