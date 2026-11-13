import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void conv_bn_2d_kernel(
    const float* input, const float* weight, const float* fused_bias,
    float* output, int batch_size, int in_channels, int in_h, int in_w,
    int out_channels, int kernel_size, int stride, int padding, bool apply_relu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
    int out_w = (in_w + 2 * padding - kernel_size) / stride + 1;
    int total_elements = batch_size * out_channels * out_h * out_w;
    if (idx >= total_elements) return;

    int b = idx / (out_channels * out_h * out_w);
    int rem = idx % (out_channels * out_h * out_w);
    int c_out = rem / (out_h * out_w);
    int y = (rem % (out_h * out_w)) / out_w;
    int x = (rem % (out_h * out_w)) % out_w;

    float sum = 0.0f;
    int h_start = y * stride - padding;
    int w_start = x * stride - padding;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int ky = 0; ky < kernel_size; ++ky) {
            for (int kx = 0; kx < kernel_size; ++kx) {
                int h_in = h_start + ky;
                int w_in = w_start + kx;
                if (h_in >= 0 && h_in < in_h && w_in >= 0 && w_in < in_w) {
                    int in_idx = ((b * in_channels + c_in) * in_h + h_in) * in_w + w_in;
                    int w_idx = ((c_out * in_channels + c_in) * kernel_size + ky) * kernel_size + kx;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
    }
    sum += fused_bias[c_out];
    output[idx] = apply_relu ? (sum > 0.0f ? sum : 0.0f) : sum;
}

torch::Tensor conv_bn_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_mean, torch::Tensor bn_var,
                              int stride, int padding, float eps, bool apply_relu) {
    auto out_channels = weight.size(0);
    auto in_channels = weight.size(1);
    auto kernel_size = weight.size(2);
    auto batch_size = input.size(0);
    auto in_h = input.size(2);
    auto in_w = input.size(3);

    auto scale = bn_weight / (bn_var + eps).sqrt();
    auto shift = bn_bias - bn_mean * scale;
    auto fused_weight = weight * scale.reshape({out_channels, 1, 1, 1});
    auto fused_bias = bias + shift;

    auto out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
    auto out_w = (in_w + 2 * padding - kernel_size) / stride + 1;
    auto output = torch::empty({batch_size, out_channels, out_h, out_w}, input.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * out_h * out_w;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    auto stream = at::cuda::getCurrentCUDAStream();

    conv_bn_2d_kernel<<<num_blocks, block_size, 0, stream>>>(
        input.data_ptr<float>(), fused_weight.data_ptr<float>(), fused_bias.data_ptr<float>(),
        output.data_ptr<float>(), batch_size, in_channels, in_h, in_w,
        out_channels, kernel_size, stride, padding, apply_relu);

    return output;
}

__global__ void depthwise_conv_bn_2d_kernel(
    const float* input, const float* weight, const float* fused_bias,
    float* output, int batch_size, int channels, int in_h, int in_w,
    int kernel_size, int stride, int padding, bool apply_relu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
    int out_w = (in_w + 2 * padding - kernel_size) / stride + 1;
    int total_elements = batch_size * channels * out_h * out_w;
    if (idx >= total_elements) return;

    int b = idx / (channels * out_h * out_w);
    int rem = idx % (channels * out_h * out_w);
    int c = rem / (out_h * out_w);
    int y = (rem % (out_h * out_w)) / out_w;
    int x = (rem % (out_h * out_w)) % out_w;

    float sum = 0.0f;
    int h_start = y * stride - padding;
    int w_start = x * stride - padding;

    for (int ky = 0; ky < kernel_size; ++ky) {
        for (int kx = 0; kx < kernel_size; ++kx) {
            int h_in = h_start + ky;
            int w_in = w_start + kx;
            if (h_in >= 0 && h_in < in_h && w_in >= 0 && w_in < in_w) {
                int in_idx = ((b * channels + c) * in_h + h_in) * in_w + w_in;
                int w_idx = (c * kernel_size + ky) * kernel_size + kx;
                sum += input[in_idx] * weight[w_idx];
            }
        }
    }
    sum += fused_bias[c];
    output[idx] = apply_relu ? (sum > 0.0f ? sum : 0.0f) : sum;
}

torch::Tensor depthwise_conv_bn_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                        torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_mean, torch::Tensor bn_var,
                                        int stride, int padding, float eps, bool apply_relu) {
    auto channels = weight.size(0);
    auto kernel_size = weight.size(2);
    auto batch_size = input.size(0);
    auto in_h = input.size(2);
    auto in_w = input.size(3);

    auto scale = bn_weight / (bn_var + eps).sqrt();
    auto shift = bn_bias - bn_mean * scale;
    auto fused_weight = weight * scale.reshape({channels, 1, 1, 1});
    auto fused_bias = bias + shift;

    auto out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
    auto out_w = (in_w + 2 * padding - kernel_size) / stride + 1;
    auto output = torch::empty({batch_size, channels, out_h, out_w}, input.options());

    const int block_size = 256;
    int total_elements = batch_size * channels * out_h * out_w;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    auto stream = at::cuda::getCurrentCUDAStream();

    depthwise_conv_bn_2d_kernel<<<num_blocks, block_size, 0, stream>>>(
        input.data_ptr<float>(), fused_weight.data_ptr<float>(), fused_bias.data_ptr<float>(),
        output.data_ptr<float>(), batch_size, channels, in_h, in_w,
        kernel_size, stride, padding, apply_relu);

    return output;
}

__global__ void sigmoid_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

torch::Tensor sigmoid_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    auto stream = at::cuda::getCurrentCUDAStream();
    sigmoid_kernel<<<num_blocks, block_size, 0, stream>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

__global__ void linear_kernel(const float* input, const float* weight, const float* bias, float* output, int in_features, int out_features, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx >= total) return;

    int b = idx / out_features;
    int o = idx % out_features;

    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += input[b * in_features + i] * weight[o * in_features + i];
    }
    output[idx] = sum + bias[o];
}

torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);
    auto output = torch::empty({batch_size, out_features}, input.options());

    int total = batch_size * out_features;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    auto stream = at::cuda::getCurrentCUDAStream();
    linear_kernel<<<num_blocks, block_size, 0, stream>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), in_features, out_features, batch_size);
    return output;
}
"""

cpp_sources = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

torch::Tensor conv_bn_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_mean, torch::Tensor bn_var,
                              int stride, int padding, float eps, bool apply_relu);

torch::Tensor depthwise_conv_bn_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                        torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_mean, torch::Tensor bn_var,
                                        int stride, int padding, float eps, bool apply_relu);

torch::Tensor sigmoid_cuda(torch::Tensor input);

torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv_bn_2d_cuda", "depthwise_conv_bn_2d_cuda", "sigmoid_cuda", "linear_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.mbconv1 = self._make_mbconv_block(32, 96, 1, 3)
        self.mbconv2 = self._make_mbconv_block(96, 144, 2, 6)
        self.mbconv3 = self._make_mbconv_block(144, 192, 2, 6)
        self.mbconv4 = self._make_mbconv_block(192, 288, 2, 6)
        self.mbconv5 = self._make_mbconv_block(288, 384, 1, 6)
        
        self.conv_final = nn.Conv2d(384, 1408, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_final = nn.BatchNorm2d(1408)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1408, num_classes)
    
    def _make_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
        layers = []
        expanded_channels = in_channels * expand_ratio
        
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(expanded_channels))
            layers.append(nn.ReLU(inplace=True))
        
        layers.append(nn.Conv2d(expanded_channels, expanded_channels, kernel_size=3, stride=stride, padding=1, groups=expanded_channels, bias=False))
        layers.append(nn.BatchNorm2d(expanded_channels))
        layers.append(nn.ReLU(inplace=True))
        
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Conv2d(expanded_channels, expanded_channels // 4, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(expanded_channels // 4, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.Sigmoid())
        
        layers.append(nn.Conv2d(expanded_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        return nn.Sequential(*layers)
    
    def _apply_conv_bn(self, x, conv, bn, apply_relu=True):
        return custom_ops.conv_bn_2d_cuda(
            x, conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var,
            conv.stride[0], conv.padding[0], bn.eps, apply_relu
        )
        
    def _apply_depthwise_conv_bn(self, x, conv, bn, apply_relu=True):
        return custom_ops.depthwise_conv_bn_2d_cuda(
            x, conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var,
            conv.stride[0], conv.padding[0], bn.eps, apply_relu
        )
        
    def _forward_mbconv(self, x, module):
        # Expansion
        x = self._apply_conv_bn(x, module[0], module[1], apply_relu=True)
        
        # Depthwise
        x = self._apply_depthwise_conv_bn(x, module[3], module[4], apply_relu=True)
        
        # Squeeze & Excitation
        x = module[6](x)  # AdaptiveAvgPool2d
        device = x.device
        ones = torch.ones(module[7].out_channels, device=device)
        zeros = torch.zeros(module[7].out_channels, device=device)
        
        # SE Conv1 + ReLU (fused)
        x = custom_ops.conv_bn_2d_cuda(x, module[7].weight, module[7].bias, ones, zeros, zeros, ones, 1, 0, 1e-5, True)
        # SE Conv2 (no ReLU)
        x = custom_ops.conv_bn_2d_cuda(x, module[9].weight, module[9].bias, ones, zeros, zeros, ones, 1, 0, 1e-5, False)
        # Sigmoid
        x = custom_ops.sigmoid_cuda(x)
        
        # Output Conv + BN (no ReLU)
        x = custom_ops.conv_bn_2d_cuda(x, module[11].weight, module[11].bias, module[12].weight, module[12].bias, 
                                       module[12].running_mean, module[12].running_var, 1, 0, 1e-5, False)
        return x
    
    def forward(self, x):
        x = self._apply_conv_bn(x, self.conv1, self.bn1, apply_relu=True)
        x = self._forward_mbconv(x, self.mbconv1)
        x = self._forward_mbconv(x, self.mbconv2)
        x = self._forward_mbconv(x, self.mbconv3)
        x = self._forward_mbconv(x, self.mbconv4)
        x = self._forward_mbconv(x, self.mbconv5)
        x = self._apply_conv_bn(x, self.conv_final, self.bn_final, apply_relu=True)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = custom_ops.linear_cuda(x, self.fc.weight, self.fc.bias)
        return x

def get_inputs():
    return [torch.rand(2, 3, 224, 224)]

def get_init_inputs():
    return [1000]