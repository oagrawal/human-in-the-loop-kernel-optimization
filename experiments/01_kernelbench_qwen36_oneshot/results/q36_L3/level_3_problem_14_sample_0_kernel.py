import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

# CUDA source code for fused BatchNorm, ReLU, and Conv2d
fused_bn_relu_conv_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_bn_relu_conv_kernel(
    const float* input,
    const float* bn_weight,
    const float* bn_bias,
    const float* bn_running_mean,
    const float* bn_running_var,
    const float* conv_weight,
    float* output,
    int N, int C_in, int C_out, int H, int W,
    float eps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    if (idx >= total) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c_out = (idx / (W * H)) % C_out;
    int n = idx / (W * H * C_out);

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < 3; ++kh) {
            int in_h = h + kh - 1;
            if (in_h < 0 || in_h >= H) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int in_w = w + kw - 1;
                if (in_w < 0 || in_w >= W) continue;

                int input_idx = ((n * C_in + c_in) * H + in_h) * W + in_w;
                int weight_idx = ((c_out * C_in + c_in) * 3 + kh) * 3 + kw;
                sum += input[input_idx] * conv_weight[weight_idx];
            }
        }
    }

    float var = bn_running_var[c_out];
    float mean = bn_running_mean[c_out];
    float inv_std = 1.0f / sqrtf(var + eps);
    float bn_out = (sum - mean) * inv_std * bn_weight[c_out] + bn_bias[c_out];

    output[idx] = bn_out > 0.0f ? bn_out : 0.0f;
}

torch::Tensor fused_bn_relu_conv_cuda(
    const torch::Tensor& input,
    const torch::Tensor& bn_weight,
    const torch::Tensor& bn_bias,
    const torch::Tensor& bn_running_mean,
    const torch::Tensor& bn_running_var,
    const torch::Tensor& conv_weight,
    float eps)
{
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = conv_weight.size(0);

    auto output = torch::zeros({N, C_out, H, W}, input.options());

    const int block_size = 256;
    int total_elems = N * C_out * H * W;
    int num_blocks = (total_elems + block_size - 1) / block_size;

    fused_bn_relu_conv_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out, H, W, eps
    );

    return output;
}
"""

fused_bn_relu_conv_cpp_source = (
    "torch::Tensor fused_bn_relu_conv_cuda("
    "const torch::Tensor& input, "
    "const torch::Tensor& bn_weight, "
    "const torch::Tensor& bn_bias, "
    "const torch::Tensor& bn_running_mean, "
    "const torch::Tensor& bn_running_var, "
    "const torch::Tensor& conv_weight, "
    "float eps);"
)

# Compile the inline CUDA code for the fused operator
fused_bn_relu_conv = load_inline(
    name="fused_bn_relu_conv",
    cpp_sources=fused_bn_relu_conv_cpp_source,
    cuda_sources=fused_bn_relu_conv_cuda_source,
    functions=["fused_bn_relu_conv_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class FusedBnReluConvLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.bn_weight = nn.Parameter(torch.ones(out_channels))
        self.bn_bias = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer('bn_running_mean', torch.zeros(out_channels))
        self.register_buffer('bn_running_var', torch.ones(out_channels))
        # Initialize weights similarly to PyTorch's default Conv2d
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, 3, 3) * math.sqrt(2.0 / out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_bn_relu_conv.fused_bn_relu_conv_cuda(
            x, self.bn_weight, self.bn_bias,
            self.bn_running_mean, self.bn_running_var,
            self.conv_weight, self.eps
        )


class ModelNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(ModelNew, self).__init__()
        layers = []
        for i in range(num_layers):
            in_ch = num_input_features + i * growth_rate
            layers.append(FusedBnReluConvLayer(in_ch, growth_rate))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Concatenated output tensor with shape (batch_size, num_output_features, height, width)
        """
        features = [x]
        for layer in self.layers:
            new_feature = layer(x)
            features.append(new_feature)
            x = torch.cat(features, 1)  # Concatenate along channel axis
        return x