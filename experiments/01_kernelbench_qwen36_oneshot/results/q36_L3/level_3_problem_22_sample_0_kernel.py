import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_conv_bn_relu_kernel(
    const float* input, const float* weight, const float* bias,
    const float* bn_mean, const float* bn_var, const float* bn_gamma, const float* bn_beta,
    float* output,
    int batch_size, int in_channels, int out_channels,
    int in_h, int in_w, int out_h, int out_w,
    int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int groups, bool use_relu6)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * out_h * out_w;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * out_h * out_w);
    int rem = idx % (out_channels * out_h * out_w);
    int c_out = rem / (out_h * out_w);
    rem %= (out_h * out_w);
    int h = rem / out_w;
    int w = rem % out_w;

    float sum = 0.0f;
    int c_in_start = c_out * (in_channels / groups);
    int c_in_end = c_in_start + (in_channels / groups);

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        for (int i = 0; i < kh; ++i) {
            for (int j = 0; j < kw; ++j) {
                int h_in = h * stride_h - pad_h + i;
                int w_in = w * stride_w - pad_w + j;
                if (h_in >= 0 && h_in < in_h && w_in >= 0 && w_in < in_w) {
                    sum += input[((n * in_channels + c_in) * in_h + h_in) * in_w + w_in] *
                           weight[((c_out * (in_channels / groups) + (c_in - c_in_start)) * kh + i) * kw + j];
                }
            }
        }
    }

    if (bias) sum += bias[c_out];

    float gamma = bn_gamma[c_out];
    float beta = bn_beta[c_out];
    float mean = bn_mean[c_out];
    float var = bn_var[c_out];
    float inv_std = rsqrtf(var + 1e-5f);

    float bn_out = gamma * (sum - mean) * inv_std + beta;

    if (use_relu6) {
        if (bn_out < 0.0f) bn_out = 0.0f;
        if (bn_out > 6.0f) bn_out = 6.0f;
    } else {
        if (bn_out < 0.0f) bn_out = 0.0f;
    }

    output[idx] = bn_out;
}

__global__ void fused_bn_relu_kernel(
    const float* input, const float* bn_mean, const float* bn_var,
    const float* bn_gamma, const float* bn_beta,
    float* output, int size, bool use_relu6)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float val = input[idx];
    float inv_std = rsqrtf(bn_var[idx] + 1e-5f);
    float out = bn_gamma[idx] * (val - bn_mean[idx]) * inv_std + bn_beta[idx];

    if (use_relu6) {
        if (out < 0.0f) out = 0.0f;
        if (out > 6.0f) out = 6.0f;
    } else {
        if (out < 0.0f) out = 0.0f;
    }

    output[idx] = out;
}

torch::Tensor fused_conv_bn_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_gamma, torch::Tensor bn_beta,
    int kh, int kw, int sh, int sw, int ph, int pw, int groups, bool use_relu6)
{
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA tensor");
    TORCH_CHECK(bn_mean.is_cuda(), "BN mean must be CUDA tensor");
    TORCH_CHECK(bn_var.is_cuda(), "BN var must be CUDA tensor");
    TORCH_CHECK(bn_gamma.is_cuda(), "BN gamma must be CUDA tensor");
    TORCH_CHECK(bn_beta.is_cuda(), "BN beta must be CUDA tensor");

    auto batch_size = input.size(0);
    auto in_channels = input.size(1);
    auto in_h = input.size(2);
    auto in_w = input.size(3);
    auto out_channels = weight.size(0);
    auto out_h = (in_h + 2 * ph - kh) / sh + 1;
    auto out_w = (in_w + 2 * pw - kw) / sw + 1;

    auto output = torch::empty({batch_size, out_channels, out_h, out_w}, input.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * out_h * out_w;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    fused_conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias_ptr,
        bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        bn_gamma.data_ptr<float>(), bn_beta.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        in_h, in_w, out_h, out_w,
        kh, kw, sh, sw, ph, pw, groups, use_relu6
    );

    return output;
}

torch::Tensor fused_bn_relu_cuda(
    torch::Tensor input, torch::Tensor bn_mean, torch::Tensor bn_var,
    torch::Tensor bn_gamma, torch::Tensor bn_beta, bool use_relu6)
{
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(bn_mean.is_cuda(), "BN mean must be CUDA tensor");
    TORCH_CHECK(bn_var.is_cuda(), "BN var must be CUDA tensor");
    TORCH_CHECK(bn_gamma.is_cuda(), "BN gamma must be CUDA tensor");
    TORCH_CHECK(bn_beta.is_cuda(), "BN beta must be CUDA tensor");

    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;

    fused_bn_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        bn_gamma.data_ptr<float>(), bn_beta.data_ptr<float>(),
        output.data_ptr<float>(), size, use_relu6
    );

    return output;
}
"""

cpp_source = """
torch::Tensor fused_conv_bn_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_mean, torch::Tensor bn_var, torch::Tensor bn_gamma, torch::Tensor bn_beta,
    int kh, int kw, int sh, int sw, int ph, int pw, int groups, bool use_relu6);

torch::Tensor fused_bn_relu_cuda(
    torch::Tensor input, torch::Tensor bn_mean, torch::Tensor bn_var,
    torch::Tensor bn_gamma, torch::Tensor bn_beta, bool use_relu6);
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_conv_bn_relu_cuda", "fused_bn_relu_cuda"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
    extra_cflags=[""],
    extra_ldflags=[""]
)

class MBConvNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super(MBConvNew, self).__init__()
        
        self.use_residual = (stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio
        
        if expand_ratio != 1:
            self.expand_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            self.expand_bn = nn.BatchNorm2d(hidden_dim)
        else:
            self.expand_conv = None
            self.expand_bn = None
        
        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, 
                                        padding=(kernel_size-1)//2, groups=hidden_dim, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(hidden_dim)
        
        self.project_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels)
    
    def _conv_bn_relu(self, x, conv, bn, use_relu6):
        weight = conv.weight
        bias = conv.bias if conv.bias is not None else torch.empty(0, device=x.device)
        bn_mean = bn.running_mean
        bn_var = bn.running_var
        bn_gamma = bn.weight
        bn_beta = bn.bias
        
        kh, kw = weight.shape[2], weight.shape[3]
        sh, sw = conv.stride[0], conv.stride[1]
        ph, pw = conv.padding[0], conv.padding[1]
        groups = conv.groups
        
        return fused_ops.fused_conv_bn_relu_cuda(
            x, weight, bias, bn_mean, bn_var, bn_gamma, bn_beta,
            kh, kw, sh, sw, ph, pw, groups, use_relu6
        )
        
    def _bn_relu(self, x, bn, use_relu6):
        return fused_ops.fused_bn_relu_cuda(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, use_relu6)

    def forward(self, x):
        identity = x
        
        if self.expand_conv is not None:
            x = self._conv_bn_relu(x, self.expand_conv, self.expand_bn, use_relu6=True)
        
        x = self._conv_bn_relu(x, self.depthwise_conv, self.depthwise_bn, use_relu6=True)
        x = self._conv_bn_relu(x, self.project_conv, self.project_bn, use_relu6=False)
        
        if self.use_residual:
            x += identity
        
        return x

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.blocks = nn.Sequential(
            MBConvNew(32, 16, kernel_size=3, stride=1, expand_ratio=1),
            MBConvNew(16, 24, kernel_size=3, stride=2, expand_ratio=6),
            MBConvNew(24, 24, kernel_size=3, stride=1, expand_ratio=6),
            MBConvNew(24, 40, kernel_size=5, stride=2, expand_ratio=6),
            MBConvNew(40, 40, kernel_size=5, stride=1, expand_ratio=6),
            MBConvNew(40, 80, kernel_size=3, stride=2, expand_ratio=6),
            MBConvNew(80, 80, kernel_size=3, stride=1, expand_ratio=6),
            MBConvNew(80, 112, kernel_size=5, stride=1, expand_ratio=6),
            MBConvNew(112, 112, kernel_size=5, stride=1, expand_ratio=6),
            MBConvNew(112, 192, kernel_size=5, stride=2, expand_ratio=6),
            MBConvNew(192, 192, kernel_size=5, stride=1, expand_ratio=6),
            MBConvNew(192, 192, kernel_size=5, stride=1, expand_ratio=6),
            MBConvNew(192, 320, kernel_size=3, stride=1, expand_ratio=6)
        )
        
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        self.fc = nn.Linear(1280, num_classes)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self._bn_relu(x, self.bn1, use_relu6=False)
        
        x = self.blocks(x)
        
        x = self.conv2(x)
        x = self._bn_relu(x, self.bn2, use_relu6=False)
        
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x