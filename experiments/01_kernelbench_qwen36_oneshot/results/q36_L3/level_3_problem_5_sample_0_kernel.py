import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/ATen.h>

__global__ void conv2d_relu_kernel(const float* input, const float* weight, const float* bias, float* output,
                                   int N, int C_in, int H_in, int W_in,
                                   int C_out, int K_h, int K_w, int stride_h, int stride_w, int pad_h, int pad_w,
                                   int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx < total) {
        int w = idx % W_out;
        int h = (idx / W_out) % H_out;
        int co = (idx / (W_out * H_out)) % C_out;
        int n = idx / (W_out * H_out * C_out);

        float val = 0.0f;
        for (int ci = 0; ci < C_in; ++ci) {
            for (int kh = 0; kh < K_h; ++kh) {
                for (int kw = 0; kw < K_w; ++kw) {
                    int hi = h * stride_h + kh - pad_h;
                    int wi = w * stride_w + kw - pad_w;
                    if (hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
                        val += input[((n * C_in + ci) * H_in + hi) * W_in + wi] *
                               weight[((co * C_in + ci) * K_h + kh) * K_w + kw];
                    }
                }
            }
        }
        val += bias[co];
        output[idx] = val > 0.0f ? val : 0.0f;
    }
}

torch::Tensor conv2d_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                               int stride_h, int stride_w, int pad_h, int pad_w) {
    TORCH_CHECK(input.device().is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(weight.device().is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.device().is_cuda(), "bias must be a CUDA tensor");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    int H_out = (H_in + 2 * pad_h - K_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - K_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    int total = N * C_out * H_out * W_out;
    int num_blocks = (total + block_size - 1) / block_size;

    conv2d_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K_h, K_w, stride_h, stride_w, pad_h, pad_w, H_out, W_out);

    return output;
}

__global__ void linear_relu_kernel(const float* input, const float* weight, const float* bias, float* output,
                                   int N, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * out_features;
    if (idx < total) {
        int n = idx / out_features;
        int o = idx % out_features;
        float val = 0.0f;
        for (int i = 0; i < in_features; ++i) {
            val += input[n * in_features + i] * weight[o * in_features + i];
        }
        val += bias[o];
        output[idx] = val > 0.0f ? val : 0.0f;
    }
}

torch::Tensor linear_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.device().is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(weight.device().is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.device().is_cuda(), "bias must be a CUDA tensor");

    int N = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({N, out_features}, input.options());

    const int block_size = 256;
    int total = N * out_features;
    int num_blocks = (total + block_size - 1) / block_size;

    linear_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, in_features, out_features);

    return output;
}
"""

cpp_sources = (
    "torch::Tensor conv2d_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, "
    "int stride_h, int stride_w, int pad_h, int pad_w);\n"
    "torch::Tensor linear_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);"
)

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv2d_relu_cuda", "linear_relu_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.num_classes = num_classes

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2)
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(384, 384, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(384, 256, kernel_size=3, padding=1)

        # Max pooling layers
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2)

        # Fully connected layers
        self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

        # Dropout layers (p=0.0 as in original)
        self.dropout1 = nn.Dropout(p=0.0)
        self.dropout2 = nn.Dropout(p=0.0)

    def forward(self, x):
        # Fused Conv2d + ReLU
        x = custom_ops.conv2d_relu_cuda(x, self.conv1.weight, self.conv1.bias, 4, 4, 2, 2)
        x = self.maxpool1(x)

        x = custom_ops.conv2d_relu_cuda(x, self.conv2.weight, self.conv2.bias, 1, 1, 2, 2)
        x = self.maxpool2(x)

        x = custom_ops.conv2d_relu_cuda(x, self.conv3.weight, self.conv3.bias, 1, 1, 1, 1)
        x = custom_ops.conv2d_relu_cuda(x, self.conv4.weight, self.conv4.bias, 1, 1, 1, 1)

        x = custom_ops.conv2d_relu_cuda(x, self.conv5.weight, self.conv5.bias, 1, 1, 1, 1)
        x = self.maxpool3(x)

        x = torch.flatten(x, 1)

        # Fused Linear + ReLU
        x = custom_ops.linear_relu_cuda(x, self.fc1.weight, self.fc1.bias)
        x = self.dropout1(x)

        x = custom_ops.linear_relu_cuda(x, self.fc2.weight, self.fc2.bias)
        x = self.dropout2(x)

        x = self.fc3(x)

        return x