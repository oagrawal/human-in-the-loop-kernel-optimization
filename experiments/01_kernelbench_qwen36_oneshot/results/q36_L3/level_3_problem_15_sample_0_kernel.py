import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define custom CUDA kernels for fused operations
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Fused BatchNorm2d + ReLU + Conv2d (3x3)
__global__ void fused_conv_bn_relu_3x3_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ weight, const float* __restrict__ bias,
    const float* __restrict__ bn_mean, const float* __restrict__ bn_var,
    const float* __restrict__ bn_weight, const float* __restrict__ bn_bias,
    int batch_size, int in_channels, int out_channels,
    int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_channels * height * width;
    if (idx >= total) return;

    int b = idx / (out_channels * height * width);
    int rem = idx % (out_channels * height * width);
    int co = rem / (height * width);
    rem = rem % (height * width);
    int h = rem / width;
    int w = rem % width;

    float sum = 0.0f;
    for (int ci = 0; ci < in_channels; ci++) {
        for (int kh = -1; kh <= 1; kh++) {
            for (int kw = -1; kw <= 1; kw++) {
                int h_in = h + kh;
                int w_in = w + kw;
                if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                    int in_idx = ((b * in_channels + ci) * height + h_in) * width + w_in;
                    float val = in[in_idx];
                    val = (val - bn_mean[ci]) * rsqrtf(bn_var[ci] + 1e-5f);
                    val = val * bn_weight[ci] + bn_bias[ci];
                    val = fmaxf(0.0f, val);

                    int w_idx = ((co * in_channels + ci) * 9 + (kh + 1) * 3 + (kw + 1));
                    sum += val * weight[w_idx];
                }
            }
        }
    }
    out[idx] = sum + bias[co];
}

// Fused BatchNorm2d + ReLU + Conv2d (1x1) + AvgPool2d (2x2)
__global__ void fused_conv_bn_relu_avgpool_1x1_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ weight, const float* __restrict__ bias,
    const float* __restrict__ bn_mean, const float* __restrict__ bn_var,
    const float* __restrict__ bn_weight, const float* __restrict__ bn_bias,
    int batch_size, int in_channels, int out_channels,
    int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int out_h = height / 2;
    int out_w = width / 2;
    int total = batch_size * out_channels * out_h * out_w;
    if (idx >= total) return;

    int b = idx / (out_channels * out_h * out_w);
    int rem = idx % (out_channels * out_h * out_w);
    int co = rem / (out_h * out_w);
    rem = rem % (out_h * out_w);
    int h_out = rem / out_w;
    int w_out = rem % out_w;

    float sum = 0.0f;
    for (int ci = 0; ci < in_channels; ci++) {
        for (int ph = 0; ph < 2; ph++) {
            for (int pw = 0; pw < 2; pw++) {
                int h_in = h_out * 2 + ph;
                int w_in = w_out * 2 + pw;
                int in_idx = ((b * in_channels + ci) * height + h_in) * width + w_in;
                float val = in[in_idx];
                val = (val - bn_mean[ci]) * rsqrtf(bn_var[ci] + 1e-5f);
                val = val * bn_weight[ci] + bn_bias[ci];
                val = fmaxf(0.0f, val);

                int w_idx = co * in_channels + ci;
                sum += val * weight[w_idx];
            }
        }
    }
    out[idx] = (sum + bias[co]) / 4.0f;
}

// Custom Linear Layer
__global__ void linear_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    const float* __restrict__ weight, const float* __restrict__ bias,
    int batch_size, int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx >= total) return;

    int b = idx / out_features;
    int o = idx % out_features;

    float sum = 0.0f;
    for (int i = 0; i < in_features; i++) {
        sum += in[(b * in_features + i)] * weight[(o * in_features + i)];
    }
    out[idx] = sum + bias[o];
}

// Custom Adaptive Average Pool2d (1x1 output)
__global__ void adaptive_avg_pool2d_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int batch_size, int channels, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * channels;
    if (idx >= total) return;

    int b = idx / channels;
    int c = idx % channels;

    float sum = 0.0f;
    int count = height * width;
    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            sum += in[((b * channels + c) * height + h) * width + w];
        }
    }
    out[idx] = sum / (float)count;
}

// C++ Wrappers
torch::Tensor fused_conv_bn_relu_3x3_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias,
                                          torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_weight, torch::Tensor bn_bias) {
    auto batch_size = in.size(0);
    auto in_channels = in.size(1);
    auto height = in.size(2);
    auto width = in.size(3);
    auto out_channels = weight.size(0);

    auto out = torch::empty({batch_size, out_channels, height, width}, in.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * height * width;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_bn_relu_3x3_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), out.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        batch_size, in_channels, out_channels, height, width);
    return out;
}

torch::Tensor fused_conv_bn_relu_avgpool_1x1_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias,
                                                  torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_weight, torch::Tensor bn_bias) {
    auto batch_size = in.size(0);
    auto in_channels = in.size(1);
    auto height = in.size(2);
    auto width = in.size(3);
    auto out_channels = weight.size(0);

    auto out = torch::empty({batch_size, out_channels, height / 2, width / 2}, in.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * (height / 2) * (width / 2);
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_bn_relu_avgpool_1x1_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), out.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        batch_size, in_channels, out_channels, height, width);
    return out;
}

torch::Tensor linear_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = in.size(0);
    auto in_features = in.size(1);
    auto out_features = weight.size(0);

    auto out = torch::empty({batch_size, out_features}, in.options());

    const int block_size = 256;
    int total_elements = batch_size * out_features;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    linear_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), out.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        batch_size, in_features, out_features);
    return out;
}

torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor in) {
    auto batch_size = in.size(0);
    auto channels = in.size(1);
    auto height = in.size(2);
    auto width = in.size(3);

    auto out = torch::empty({batch_size, channels}, in.options());

    const int block_size = 256;
    int total_elements = batch_size * channels;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    adaptive_avg_pool2d_kernel<<<num_blocks, block_size>>>(
        in.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, channels, height, width);
    return out;
}
"""

cpp_source = (
    "torch::Tensor fused_conv_bn_relu_3x3_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias,"
    "torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_weight, torch::Tensor bn_bias);"
    "torch::Tensor fused_conv_bn_relu_avgpool_1x1_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias,"
    "torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_weight, torch::Tensor bn_bias);"
    "torch::Tensor linear_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias);"
    "torch::Tensor adaptive_avg_pool2d_cuda(torch::Tensor in);"
)

# Compile inline CUDA code
custom_ops = load_inline(
    name="custom_densenet_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_conv_bn_relu_3x3_cuda", "fused_conv_bn_relu_avgpool_1x1_cuda", "linear_cuda", "adaptive_avg_pool2d_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[]
)


class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)

    def _make_layer(self, in_features: int, growth_rate: int):
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.0)
        )

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            bn = layer[0]
            conv = layer[2]
            
            # Prepare tensors for custom op
            weight = conv.weight
            bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=x.device)
            bn_mean = bn.running_mean
            bn_var = bn.running_var
            bn_weight = bn.weight
            bn_bias = bn.bias
            
            with torch.no_grad():
                new_feature = custom_ops.fused_conv_bn_relu_3x3_cuda(x, weight, bias, bn_mean, bn_var, bn_weight, bn_bias)
            
            features.append(new_feature)
            x = torch.cat(features, 1)
        return x


class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(TransitionLayer, self).__init__()
        self.transition = nn.Sequential(
            nn.BatchNorm2d(num_input_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        
        weight = conv.weight
        bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=x.device)
        bn_mean = bn.running_mean
        bn_var = bn.running_var
        bn_weight = bn.weight
        bn_bias = bn.bias
        
        with torch.no_grad():
            return custom_ops.fused_conv_bn_relu_avgpool_1x1_cuda(x, weight, bias, bn_mean, bn_var, bn_weight, bn_bias)


class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
        super(ModelNew, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        num_features = 64
        block_layers = [6, 12, 24, 16]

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

        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)

        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)

        # Final BN + ReLU handled by PyTorch for simplicity, or could be fused
        x = self.final_bn(x)
        x = F.relu(x, inplace=True)
        
        # Custom Adaptive Avg Pool
        x = custom_ops.adaptive_avg_pool2d_cuda(x).view(x.size(0), -1)
        
        # Custom Linear
        weight = self.classifier.weight
        bias = self.classifier.bias
        with torch.no_grad():
            x = custom_ops.linear_cuda(x, weight, bias)
        return x