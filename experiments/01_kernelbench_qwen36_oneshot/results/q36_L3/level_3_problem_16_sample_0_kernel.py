import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA source code for fused convolution, batch norm, and ReLU
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_relu_3x3_kernel(const float* input, const float* weight, const float* bias, float* output,
                                     int N, int C_out, int C_in, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    if (idx >= total) return;

    int iW = idx % W;
    int iH = (idx / W) % H;
    int iC = (idx / (W * H)) % C_out;
    int iN = idx / (W * H * C_out);

    float sum = bias[iC];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int h_in = iH + k - 1;
            int w_in = iW + j - 1;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                #pragma unroll
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    int w_idx = (iC * C_in + c_in) * 9 + k * 3 + j;
                    int in_idx = ((iN * C_in + c_in) * H + h_in) * W + w_in;
                    sum += weight[w_idx] * input[in_idx];
                }
            }
        }
    }
    output[idx] = sum > 0.0f ? sum : 0.0f;
}

__global__ void conv_relu_1x1_kernel(const float* input, const float* weight, const float* bias, float* output,
                                     int N, int C_out, int C_in, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    if (idx >= total) return;

    int iW = idx % W;
    int iH = (idx / W) % H;
    int iC = (idx / (W * H)) % C_out;
    int iN = idx / (W * H * C_out);

    float sum = bias[iC];
    #pragma unroll
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int w_idx = iC * C_in + c_in;
        int in_idx = ((iN * C_in + c_in) * H + iH) * W + iW;
        sum += weight[w_idx] * input[in_idx];
    }
    output[idx] = sum > 0.0f ? sum : 0.0f;
}

torch::Tensor conv_relu_3x3_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = weight.size(0);
    auto out = torch::zeros({N, C_out, H, W}, input.options());

    const int block_size = 256;
    const int num_blocks = (N * C_out * H * W + block_size - 1) / block_size;

    conv_relu_3x3_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, C_out, C_in, H, W
    );
    return out;
}

torch::Tensor conv_relu_1x1_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = weight.size(0);
    auto out = torch::zeros({N, C_out, H, W}, input.options());

    const int block_size = 256;
    const int num_blocks = (N * C_out * H * W + block_size - 1) / block_size;

    conv_relu_1x1_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        out.data_ptr<float>(), N, C_out, C_in, H, W
    );
    return out;
}
"""

cpp_source = """
torch::Tensor conv_relu_3x3_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor conv_relu_1x1_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile inline CUDA extension
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_relu_3x3_cuda", "conv_relu_1x1_cuda"],
    verbose=False,
    extra_cflags=["-O3", "-std=c++14"],
    extra_ldflags=[""]
)

def fuse_bn_conv(conv, bn):
    """Fuses BatchNorm2d statistics into Conv2d weights and bias for FP32."""
    w = conv.weight.data
    b = conv.bias.data if conv.bias is not None else torch.zeros_like(w[0])
    bn_w = bn.weight.data
    bn_b = bn.bias.data
    bn_mean = bn.running_mean.data
    bn_var = bn.running_var.data
    eps = bn.eps

    std = (bn_var + eps).sqrt()
    w_f = w / std.view(-1, 1, 1, 1)
    b_f = (b - bn_mean) / std * bn_w + bn_b
    return w_f, b_f

class FusedConvBNReLU3x3(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.fused_w, self.fused_b = fuse_bn_conv(self.conv, self.bn)
        self.fused_w.requires_grad = False
        self.fused_b.requires_grad = False

    def forward(self, x):
        return fused_ops.conv_relu_3x3_cuda(x, self.fused_w, self.fused_b)

class FusedConvBNReLU1x1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.fused_w, self.fused_b = fuse_bn_conv(self.conv, self.bn)
        self.fused_w.requires_grad = False
        self.fused_b.requires_grad = False

    def forward(self, x):
        return fused_ops.conv_relu_1x1_cuda(x, self.fused_w, self.fused_b)

class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(FusedConvBNReLU3x3(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feature = layer(x)
            features.append(new_feature)
            x = torch.cat(features, 1)
        return x

class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(TransitionLayer, self).__init__()
        self.conv_bn_relu = FusedConvBNReLU1x1(num_input_features, num_output_features)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.conv_bn_relu(x))

class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
        super(ModelNew, self).__init__()

        # Initial convolution and pooling
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Each dense block is followed by a transition layer, except the last one
        num_features = 64
        block_layers = [6, 12, 48, 32]

        self.dense_blocks = nn.ModuleList()
        self.transition_layers = nn.ModuleList()

        for i, num_layers in enumerate(block_layers):
            block = DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
            self.dense_blocks.append(block)
            num_features = num_features + num_layers * growth_rate

            if i != len(block_layers) - 1:
                transition = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                self.transition_layers.append(transition)
                num_features = num_features // 2

        # Final batch norm and classifier
        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)

        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)

        x = self.final_bn(x)
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        x = self.classifier(x)
        return x