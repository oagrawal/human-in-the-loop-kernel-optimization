import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernels for fused operations
cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_bn_relu_kernel(const float* input, const float* gamma, const float* beta, const float* running_mean, const float* running_var, float eps, float* out, int size, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int c = idx % channels;
        float x = input[idx];
        float mean = running_mean[c];
        float var = running_var[c];
        float w = gamma[c];
        float b = beta[c];
        // Batch Normalization: (x - mean) / sqrt(var + eps) * gamma + beta
        float bn_val = (x - mean) * rsqrtf(var + eps) * w + b;
        // ReLU
        out[idx] = fmaxf(0.0f, bn_val);
    }
}

__global__ void fused_bn_add_relu_kernel(const float* input, const float* gamma, const float* beta, const float* running_mean, const float* running_var, float eps, const float* identity, float* out, int size, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int c = idx % channels;
        float x = input[idx];
        float mean = running_mean[c];
        float var = running_var[c];
        float w = gamma[c];
        float b = beta[c];
        // Batch Normalization
        float bn_val = (x - mean) * rsqrtf(var + eps) * w + b;
        // Add identity
        float res = bn_val + identity[idx];
        // ReLU
        out[idx] = fmaxf(0.0f, res);
    }
}

torch::Tensor fused_bn_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto size = input.numel();
    auto channels = input.size(1);
    auto out = torch::zeros_like(input);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    fused_bn_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps, out.data_ptr<float>(), size, channels);
    return out;
}

torch::Tensor fused_bn_add_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps, torch::Tensor identity) {
    auto size = input.numel();
    auto channels = input.size(1);
    auto out = torch::zeros_like(input);
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    fused_bn_add_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps, identity.data_ptr<float>(), out.data_ptr<float>(), size, channels);
    return out;
}
"""

cpp_source = """
torch::Tensor fused_bn_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor fused_bn_add_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps, torch::Tensor identity);
"""

# Compile the inline CUDA code
optimized_ops = load_inline(
    name="optimized_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_bn_relu_cuda", "fused_bn_add_relu_cuda"],
    verbose=True,
    extra_cflags=["-std=c++14"],
    extra_ldflags=[""],
)


class BottleneckNew(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BottleneckNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        # Replace BN1 with custom parameters
        self.bn1_gamma = nn.Parameter(torch.ones(out_channels))
        self.bn1_beta = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer('bn1_running_mean', torch.zeros(out_channels))
        self.register_buffer('bn1_running_var', torch.ones(out_channels))
        self.bn1_eps = 1e-5

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        # Replace BN2 with custom parameters
        self.bn2_gamma = nn.Parameter(torch.ones(out_channels))
        self.bn2_beta = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer('bn2_running_mean', torch.zeros(out_channels))
        self.register_buffer('bn2_running_var', torch.ones(out_channels))
        self.bn2_eps = 1e-5

        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        # Replace BN3 with custom parameters
        self.bn3_gamma = nn.Parameter(torch.ones(out_channels * self.expansion))
        self.bn3_beta = nn.Parameter(torch.zeros(out_channels * self.expansion))
        self.register_buffer('bn3_running_mean', torch.zeros(out_channels * self.expansion))
        self.register_buffer('bn3_running_var', torch.ones(out_channels * self.expansion))
        self.bn3_eps = 1e-5

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        # Fused BN1 + ReLU
        out = optimized_ops.fused_bn_relu_cuda(out, self.bn1_gamma, self.bn1_beta, self.bn1_running_mean, self.bn1_running_var, self.bn1_eps)

        out = self.conv2(out)
        # Fused BN2 + ReLU
        out = optimized_ops.fused_bn_relu_cuda(out, self.bn2_gamma, self.bn2_beta, self.bn2_running_mean, self.bn2_running_var, self.bn2_eps)

        out = self.conv3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)

        # Fused BN3 + Add + ReLU
        out = optimized_ops.fused_bn_add_relu_cuda(out, self.bn3_gamma, self.bn3_beta, self.bn3_running_mean, self.bn3_running_var, self.bn3_eps, identity)

        return out


class ModelNew(nn.Module):
    def __init__(self, layers, num_classes=1000):
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        # Replace BN1 with custom parameters
        self.bn1_gamma = nn.Parameter(torch.ones(self.in_channels))
        self.bn1_beta = nn.Parameter(torch.zeros(self.in_channels))
        self.register_buffer('bn1_running_mean', torch.zeros(self.in_channels))
        self.register_buffer('bn1_running_var', torch.ones(self.in_channels))
        self.bn1_eps = 1e-5

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        block = BottleneckNew

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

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
        # Fused BN1 + ReLU for the first layer
        x = optimized_ops.fused_bn_relu_cuda(x, self.bn1_gamma, self.bn1_beta, self.bn1_running_mean, self.bn1_running_var, self.bn1_eps)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x