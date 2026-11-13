import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void bn_relu_2d_kernel(const float* input, const float* weight, const float* bias,
                                  const float* running_mean, const float* running_var,
                                  float* output, int batch_size, int channels, int height, int width, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * height * width;
    if (idx < total_elements) {
        int c = (idx / (height * width)) % channels;
        float val = input[idx];
        val = (val - running_mean[c]) / sqrtf(running_var[c] + eps);
        val = val * weight[c] + bias[c];
        output[idx] = fmaxf(0.0f, val);
    }
}

__global__ void bn_2d_kernel(const float* input, const float* weight, const float* bias,
                             const float* running_mean, const float* running_var,
                             float* output, int batch_size, int channels, int height, int width, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * height * width;
    if (idx < total_elements) {
        int c = (idx / (height * width)) % channels;
        float val = input[idx];
        val = (val - running_mean[c]) / sqrtf(running_var[c] + eps);
        output[idx] = val * weight[c] + bias[c];
    }
}

__global__ void add_relu_2d_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = a[idx] + b[idx];
        out[idx] = fmaxf(0.0f, val);
    }
}

torch::Tensor bn_relu_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto output = torch::zeros_like(input);
    const int block_size = 256;
    const int num_blocks = (batch_size * channels * height * width + block_size - 1) / block_size;
    bn_relu_2d_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                                                  running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                                  output.data_ptr<float>(), batch_size, channels, height, width, eps);
    return output;
}

torch::Tensor bn_2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                         torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto batch_size = input.size(0);
    auto channels = input.size(1);
    auto height = input.size(2);
    auto width = input.size(3);
    auto output = torch::zeros_like(input);
    const int block_size = 256;
    const int num_blocks = (batch_size * channels * height * width + block_size - 1) / block_size;
    bn_2d_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
                                             running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
                                             output.data_ptr<float>(), batch_size, channels, height, width, eps);
    return output;
}

torch::Tensor add_relu_2d_cuda(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    add_relu_2d_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

cpp_source = """
torch::Tensor bn_relu_2d_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, float);
torch::Tensor bn_2d_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, float);
torch::Tensor add_relu_2d_cuda(torch::Tensor, torch::Tensor);
"""

# Compile and load custom operators
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["bn_relu_2d_cuda", "bn_2d_cuda", "add_relu_2d_cuda"],
    verbose=False,
)

class BasicBlockNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = custom_ops.bn_relu_2d_cuda(out, self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var, self.bn1.eps)
        
        out = self.conv2(out)
        out = custom_ops.bn_2d_cuda(out, self.bn2.weight, self.bn2.bias, self.bn2.running_mean, self.bn2.running_var, self.bn2.eps)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out = custom_ops.add_relu_2d_cuda(out, identity)
        return out

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = 64
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(BasicBlockNew, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlockNew, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlockNew, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlockNew, 512, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlockNew.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = custom_ops.bn_relu_2d_cuda(x, self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var, self.bn1.eps)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x