import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_sources = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void conv2d_relu_kernel(const float* input, const float* weight, const float* bias, float* output,
                                   int batch, int in_channels, int in_height, int in_width,
                                   int out_channels, int out_height, int out_width,
                                   int kernel_size, int padding, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * out_channels * out_height * out_width;
    if (idx >= total) return;

    int b = idx / (out_channels * out_height * out_width);
    int oc = (idx % (out_channels * out_height * out_width)) / (out_height * out_width);
    int oh = (idx % (out_height * out_width)) / out_width;
    int ow = idx % out_width;

    float sum = 0.0f;
    int ih_start = oh * stride - padding;
    int iw_start = ow * stride - padding;

    for (int ic = 0; ic < in_channels; ++ic) {
        for (int ky = 0; ky < kernel_size; ++ky) {
            int ih = ih_start + ky;
            if (ih < 0 || ih >= in_height) continue;
            for (int kx = 0; kx < kernel_size; ++kx) {
                int iw = iw_start + kx;
                if (iw < 0 || iw >= in_width) continue;

                float inp_val = input[(b * in_channels + ic) * in_height * in_width + ih * in_width + iw];
                float w_val = weight[(oc * in_channels + ic) * kernel_size * kernel_size + ky * kernel_size + kx];
                sum += inp_val * w_val;
            }
        }
    }
    if (bias) sum += bias[oc];
    output[idx] = fmaxf(sum, 0.0f);
}

__global__ void maxpool2d_kernel(const float* input, float* output,
                                 int batch, int channels, int in_height, int in_width,
                                 int out_height, int out_width,
                                 int kernel_size, int padding, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * out_height * out_width;
    if (idx >= total) return;

    int b = idx / (channels * out_height * out_width);
    int c = (idx % (channels * out_height * out_width)) / (out_height * out_width);
    int oh = (idx % (out_height * out_width)) / out_width;
    int ow = idx % out_width;

    float max_val = -FLT_MAX;
    int ih_start = oh * stride - padding;
    int iw_start = ow * stride - padding;

    for (int ky = 0; ky < kernel_size; ++ky) {
        int ih = ih_start + ky;
        if (ih < 0 || ih >= in_height) continue;
        for (int kx = 0; kx < kernel_size; ++kx) {
            int iw = iw_start + kx;
            if (iw < 0 || iw >= in_width) continue;
            float val = input[(b * channels + c) * in_height * in_width + ih * in_width + iw];
            if (val > max_val) max_val = val;
        }
    }
    output[idx] = max_val;
}

__global__ void adaptive_avgpool2d_kernel(const float* input, float* output,
                                          int batch, int channels, int in_height, int in_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels;
    if (idx >= total) return;

    int b = idx / channels;
    int c = idx % channels;

    float sum = 0.0f;
    int total_pixels = in_height * in_width;
    const float* input_ptr = input + (b * channels + c) * in_height * in_width;
    for (int i = 0; i < total_pixels; ++i) {
        sum += input_ptr[i];
    }
    output[idx] = sum / total_pixels;
}

torch::Tensor conv2d_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int out_h, int out_w) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(bias.is_cuda(), "Bias must be CUDA");

    int batch = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int padding = 0;
    int stride = 1;

    auto output = torch::empty({batch, out_channels, out_h, out_w}, input.options());

    const int block_size = 256;
    int total = batch * out_channels * out_h * out_w;
    int num_blocks = (total + block_size - 1) / block_size;

    conv2d_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch, in_channels, in_height, in_width,
        out_channels, out_h, out_w,
        kernel_size, padding, stride
    );
    return output;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int out_h, int out_w, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");

    int batch = input.size(0);
    int channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    auto output = torch::empty({batch, channels, out_h, out_w}, input.options());

    const int block_size = 256;
    int total = batch * channels * out_h * out_w;
    int num_blocks = (total + block_size - 1) / block_size;

    maxpool2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch, channels, in_height, in_width,
        out_h, out_w,
        kernel_size, padding, stride
    );
    return output;
}

torch::Tensor adaptive_avgpool2d_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");

    int batch = input.size(0);
    int channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    auto output = torch::empty({batch, channels, 1, 1}, input.options());

    const int block_size = 256;
    int total = batch * channels;
    int num_blocks = (total + block_size - 1) / block_size;

    adaptive_avgpool2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch, channels, in_height, in_width
    );
    return output;
}
"""

cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor conv2d_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int out_h, int out_w);
torch::Tensor maxpool2d_cuda(torch::Tensor input, int out_h, int out_w, int kernel_size, int stride, int padding);
torch::Tensor adaptive_avgpool2d_cuda(torch::Tensor input);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["conv2d_relu_cuda", "maxpool2d_cuda", "adaptive_avgpool2d_cuda"],
    verbose=True,
    extra_cuda_cflags=["-O3"],
    extra_cflags=[""]
)


def conv2d_relu(input, weight, bias, padding=0, stride=1):
    batch, in_ch, in_h, in_w = input.shape
    out_ch = weight.shape[0]
    k = weight.shape[2]
    out_h = (in_h + 2 * padding - k) // stride + 1
    out_w = (in_w + 2 * padding - k) // stride + 1
    return custom_ops.conv2d_relu_cuda(input, weight, bias, out_h, out_w)


def maxpool2d(input, kernel_size=3, stride=2, padding=0):
    batch, ch, in_h, in_w = input.shape
    out_h = (in_h + 2 * padding - kernel_size + stride - 1) // stride + 1
    out_w = (in_w + 2 * padding - kernel_size + stride - 1) // stride + 1
    return custom_ops.maxpool2d_cuda(input, out_h, out_w, kernel_size, stride, padding)


def adaptive_avgpool2d(input):
    return custom_ops.adaptive_avgpool2d_cuda(input)


class FireModuleNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        super(FireModuleNew, self).__init__()
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = conv2d_relu(x, self.squeeze.weight, self.squeeze.bias, padding=0, stride=1)
        return torch.cat([
            conv2d_relu(x, self.expand1x1.weight, self.expand1x1.bias, padding=0, stride=1),
            conv2d_relu(x, self.expand3x3.weight, self.expand3x3.bias, padding=1, stride=1)
        ], 1)


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(3, 96, kernel_size=7, stride=2)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        
        self.fire1 = FireModuleNew(96, 16, 64, 64)
        self.fire2 = FireModuleNew(128, 16, 64, 64)
        self.fire3 = FireModuleNew(128, 32, 128, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        
        self.fire4 = FireModuleNew(256, 32, 128, 128)
        self.fire5 = FireModuleNew(256, 48, 192, 192)
        self.fire6 = FireModuleNew(384, 48, 192, 192)
        self.fire7 = FireModuleNew(384, 64, 256, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        
        self.fire8 = FireModuleNew(512, 64, 256, 256)
        self.classifier_conv = nn.Conv2d(512, num_classes, kernel_size=1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = conv2d_relu(x, self.conv1.weight, self.conv1.bias, padding=0, stride=2)
        x = maxpool2d(x, 3, 2, 0)
        
        x = self.fire1(x)
        x = self.fire2(x)
        x = self.fire3(x)
        
        x = maxpool2d(x, 3, 2, 0)
        
        x = self.fire4(x)
        x = self.fire5(x)
        x = self.fire6(x)
        x = self.fire7(x)
        
        x = maxpool2d(x, 3, 2, 0)
        
        x = self.fire8(x)
        x = conv2d_relu(x, self.classifier_conv.weight, self.classifier_conv.bias, padding=0, stride=1)
        x = adaptive_avgpool2d(x)
        return torch.flatten(x, 1)