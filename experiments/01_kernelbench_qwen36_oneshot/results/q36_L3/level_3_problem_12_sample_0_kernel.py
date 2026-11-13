import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused Conv2d+ReLU and Linear+ReLU
cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Fused Conv2d + ReLU kernel
__global__ void conv2d_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_height,
    int kernel_width,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    int n = blockIdx.w * blockDim.w + threadIdx.w;

    if (n >= batch_size || k >= out_channels || h >= out_height || w >= out_width) return;

    float sum = 0.0f;
    int base_in = n * in_channels * in_height * in_width;
    int base_out = n * out_channels * out_height * out_width;
    int base_weight = k * in_channels * kernel_height * kernel_width;

    for (int c = 0; c < in_channels; ++c) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int in_h = h * stride_h - padding_h + kh;
                int in_w = w * stride_w - padding_w + kw;
                if (in_h >= 0 && in_h < in_height && in_w >= 0 && in_w < in_width) {
                    int in_idx = base_in + c * in_height * in_width + in_h * in_width + in_w;
                    int w_idx = base_weight + c * kernel_height * kernel_width + kh * kernel_width + kw;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
    }

    if (bias != nullptr) {
        sum += bias[k];
    }

    // ReLU activation
    output[base_out + k * out_height * out_width + h * out_width + w] = (sum > 0.0f) ? sum : 0.0f;
}

// Fused Linear + ReLU kernel
__global__ void linear_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_features,
    int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx >= total_elements) return;

    int n = idx / out_features;
    int k = idx % out_features;

    float sum = 0.0f;
    int base_in = n * in_features;
    int base_weight = k * in_features;

    for (int m = 0; m < in_features; ++m) {
        sum += input[base_in + m] * weight[base_weight + m];
    }

    if (bias != nullptr) {
        sum += bias[k];
    }

    // ReLU activation
    output[idx] = (sum > 0.0f) ? sum : 0.0f;
}

// Wrapper for conv2d_relu
torch::Tensor conv2d_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto in_height = input.size(2);
    auto in_width = input.size(3);
    
    auto out_channels = weight.size(0);
    auto kernel_height = weight.size(2);
    auto kernel_width = weight.size(3);
    
    auto out_height = (in_height + 2 * padding_h - kernel_height) / stride_h + 1;
    auto out_width = (in_width + 2 * padding_w - kernel_width) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());
    
    const int block_size = 256;
    dim3 grid(out_width, out_height, out_channels, batch_size);
    dim3 block(block_size);
    
    // Adjust grid dimensions to fit block size
    grid.x = (out_width + block.x - 1) / block.x;
    grid.y = (out_height + block.y - 1) / block.y;
    grid.z = (out_channels + block.z - 1) / block.z;
    grid.w = (batch_size + block.w - 1) / block.w;
    
    conv2d_relu_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        out_height,
        out_width,
        kernel_height,
        kernel_width,
        stride_h,
        stride_w,
        padding_h,
        padding_w
    );
    
    return output;
}

// Wrapper for linear_relu
torch::Tensor linear_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);
    
    auto output = torch::empty({batch_size, out_features}, input.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_features;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    linear_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );
    
    return output;
}
"""

cpp_source = """
torch::Tensor conv2d_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);

torch::Tensor linear_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);
"""

# Compile custom operators
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv2d_relu_cuda", "linear_relu_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcudart"],
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes
        
        # Define layers
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=True)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=True)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=True)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=True)
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=True)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=True)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=True)
        self.conv3_4 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=True)
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=True)
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv4_4 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv5_1 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv5_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv5_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        self.conv5_4 = nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=True)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(512 * 7 * 7, 4096, bias=True)
        self.fc2 = nn.Linear(4096, 4096, bias=True)
        self.fc3 = nn.Linear(4096, num_classes, bias=True)
        
        # Custom fused operators
        self.fused_conv_relu = custom_ops.conv2d_relu_cuda
        self.fused_linear_relu = custom_ops.linear_relu_cuda

    def _conv_relu(self, x, conv_layer):
        weight = conv_layer.weight
        bias = conv_layer.bias
        return self.fused_conv_relu(x, weight, bias, 1, 1, 1, 1)

    def _linear_relu(self, x, linear_layer):
        weight = linear_layer.weight
        bias = linear_layer.bias
        return self.fused_linear_relu(x, weight, bias)

    def forward(self, x):
        # Block 1
        x = self._conv_relu(x, self.conv1_1)
        x = self._conv_relu(x, self.conv1_2)
        x = self.pool(x)
        
        # Block 2
        x = self._conv_relu(x, self.conv2_1)
        x = self._conv_relu(x, self.conv2_2)
        x = self.pool(x)
        
        # Block 3
        x = self._conv_relu(x, self.conv3_1)
        x = self._conv_relu(x, self.conv3_2)
        x = self._conv_relu(x, self.conv3_3)
        x = self._conv_relu(x, self.conv3_4)
        x = self.pool(x)
        
        # Block 4
        x = self._conv_relu(x, self.conv4_1)
        x = self._conv_relu(x, self.conv4_2)
        x = self._conv_relu(x, self.conv4_3)
        x = self._conv_relu(x, self.conv4_4)
        x = self.pool(x)
        
        # Block 5
        x = self._conv_relu(x, self.conv5_1)
        x = self._conv_relu(x, self.conv5_2)
        x = self._conv_relu(x, self.conv5_3)
        x = self._conv_relu(x, self.conv5_4)
        x = self.pool(x)
        
        # Classifier
        x = torch.flatten(x, 1)
        x = self._linear_relu(x, self.fc1)
        x = self._linear_relu(x, self.fc2)
        x = self._linear_relu(x, self.fc3)
        
        return x