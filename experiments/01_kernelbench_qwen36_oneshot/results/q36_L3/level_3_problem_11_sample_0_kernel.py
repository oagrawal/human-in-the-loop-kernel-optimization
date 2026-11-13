import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import math

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv2d_relu_kernel(const float* in, const float* weight, const float* bias, float* out,
                                   int N, int C_in, int H_in, int W_in,
                                   int C_out, int K, int P, int S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H_out = (H_in + 2 * P - K) / S + 1;
    int W_out = (W_in + 2 * P - K) / S + 1;
    int total_elements = N * C_out * H_out * W_out;

    if (idx >= total_elements) return;

    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);

    float sum = bias[c_out];

    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int ih = h + kh - P;
                int iw = w + kw - P;
                if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
                    sum += in[(n * C_in + c_in) * H_in * W_in + ih * W_in + iw] *
                           weight[(c_out * C_in + c_in) * K * K + kh * K + kw];
                }
            }
        }
    }
    out[idx] = sum > 0.0f ? sum : 0.0f;
}

torch::Tensor conv2d_relu_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias) {
    auto N = in.size(0);
    auto C_in = in.size(1);
    auto H_in = in.size(2);
    auto W_in = in.size(3);
    auto C_out = weight.size(0);
    auto K = weight.size(2);
    auto P = 1;
    auto S = 1;
    auto H_out = (H_in + 2 * P - K) / S + 1;
    auto W_out = (W_in + 2 * P - K) / S + 1;

    auto out = torch::zeros({N, C_out, H_out, W_out}, in.options());

    const int block_size = 256;
    const int num_blocks = (N * C_out * H_out * W_out + block_size - 1) / block_size;

    conv2d_relu_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, C_in, H_in, W_in, C_out, K, P, S
    );
    return out;
}

__global__ void linear_relu_kernel(const float* in, const float* weight, const float* bias, float* out,
                                   int N, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * K;

    if (idx >= total_elements) return;

    int k = idx % K;
    int n = idx / K;

    float sum = bias[k];
    for (int m = 0; m < M; ++m) {
        sum += in[n * M + m] * weight[k * M + m];
    }
    out[idx] = sum > 0.0f ? sum : 0.0f;
}

torch::Tensor linear_relu_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias) {
    auto N = in.size(0);
    auto M = in.size(1);
    auto K = weight.size(0);

    auto out = torch::zeros({N, K}, in.options());

    const int block_size = 256;
    const int num_blocks = (N * K + block_size - 1) / block_size;

    linear_relu_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, M, K
    );
    return out;
}
"""

cpp_source = """
torch::Tensor conv2d_relu_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias);
torch::Tensor linear_relu_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias);
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv2d_relu_cuda", "linear_relu_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""]
)

class FusedConv2dReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return fused_ops.conv2d_relu_cuda(x.contiguous(), self.weight, self.bias)

class FusedLinearReLU(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return fused_ops.linear_relu_cuda(x.contiguous(), self.weight, self.bias)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            FusedConv2dReLU(3, 64, 3, 1, 1),
            FusedConv2dReLU(64, 64, 3, 1, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            FusedConv2dReLU(64, 128, 3, 1, 1),
            FusedConv2dReLU(128, 128, 3, 1, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            FusedConv2dReLU(128, 256, 3, 1, 1),
            FusedConv2dReLU(256, 256, 3, 1, 1),
            FusedConv2dReLU(256, 256, 3, 1, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            FusedConv2dReLU(256, 512, 3, 1, 1),
            FusedConv2dReLU(512, 512, 3, 1, 1),
            FusedConv2dReLU(512, 512, 3, 1, 1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            FusedConv2dReLU(512, 512, 3, 1, 1),
            FusedConv2dReLU(512, 512, 3, 1, 1),
            FusedConv2dReLU(512, 512, 3, 1, 1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.classifier = nn.Sequential(
            FusedLinearReLU(512 * 7 * 7, 4096),
            FusedLinearReLU(4096, 4096),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x