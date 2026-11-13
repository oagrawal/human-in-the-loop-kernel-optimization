import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for operator fusion: Conv + BatchNorm + (ReLU)
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_bn_relu_kernel(
    const float* input, const float* weight, const float* bias,
    const float* bn_gamma, const float* bn_beta, const float* bn_mean, const float* bn_var,
    float* output, int N, int C_in, int C_out, int H_in, int W_in, int H_out, int W_out,
    int kH, int kW, int padH, int padW, int groups) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int co = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h = rem / W_out;
    int w = rem % W_out;

    float sum = 0.0f;
    int group = co % groups;
    int ci_start = group * (C_in / groups);
    int channels_per_group = C_in / groups;

    for (int ci = ci_start; ci < ci_start + channels_per_group; ++ci) {
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                int hi = h + kh - padH;
                int wi = w + kw - padW;
                if (hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
                    float val = input[((n * C_in + ci) * H_in + hi) * W_in + wi];
                    int w_idx = ((co * channels_per_group + (ci - ci_start)) * kH + kh) * kW + kw;
                    sum += val * weight[w_idx];
                }
            }
        }
    }
    sum += bias[co];
    float inv_std = rsqrtf(bn_var[co] + 1e-5f);
    sum = (sum - bn_mean[co]) * inv_std * bn_gamma[co] + bn_beta[co];
    output[idx] = fmaxf(0.0f, sum);
}

__global__ void conv_bn_kernel(
    const float* input, const float* weight, const float* bias,
    const float* bn_gamma, const float* bn_beta, const float* bn_mean, const float* bn_var,
    float* output, int N, int C_in, int C_out, int H_in, int W_in, int H_out, int W_out,
    int kH, int kW, int padH, int padW, int groups) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int co = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h = rem / W_out;
    int w = rem % W_out;

    float sum = 0.0f;
    int group = co % groups;
    int ci_start = group * (C_in / groups);
    int channels_per_group = C_in / groups;

    for (int ci = ci_start; ci < ci_start + channels_per_group; ++ci) {
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                int hi = h + kh - padH;
                int wi = w + kw - padW;
                if (hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
                    float val = input[((n * C_in + ci) * H_in + hi) * W_in + wi];
                    int w_idx = ((co * channels_per_group + (ci - ci_start)) * kH + kh) * kW + kw;
                    sum += val * weight[w_idx];
                }
            }
        }
    }
    sum += bias[co];
    float inv_std = rsqrtf(bn_var[co] + 1e-5f);
    output[idx] = (sum - bn_mean[co]) * inv_std * bn_gamma[co] + bn_beta[co];
}

torch::Tensor fused_conv_bn_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                      torch::Tensor bn_gamma, torch::Tensor bn_beta, torch::Tensor bn_mean, torch::Tensor bn_var,
                                      int kH, int kW, int padH, int padW, int groups) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto H_out = H_in + 2 * padH - kH + 1;
    auto W_out = W_in + 2 * padW - kW + 1;

    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    int total = N * C_out * H_out * W_out;
    int num_blocks = (total + block_size - 1) / block_size;

    conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        bn_gamma.data_ptr<float>(), bn_beta.data_ptr<float>(), bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        output.data_ptr<float>(), N, C_in, C_out, H_in, W_in, H_out, W_out,
        kH, kW, padH, padW, groups);

    return output;
}

torch::Tensor fused_conv_bn_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 torch::Tensor bn_gamma, torch::Tensor bn_beta, torch::Tensor bn_mean, torch::Tensor bn_var,
                                 int kH, int kW, int padH, int padW, int groups) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto H_out = H_in + 2 * padH - kH + 1;
    auto W_out = W_in + 2 * padW - kW + 1;

    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    int total = N * C_out * H_out * W_out;
    int num_blocks = (total + block_size - 1) / block_size;

    conv_bn_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        bn_gamma.data_ptr<float>(), bn_beta.data_ptr<float>(), bn_mean.data_ptr<float>(), bn_var.data_ptr<float>(),
        output.data_ptr<float>(), N, C_in, C_out, H_in, W_in, H_out, W_out,
        kH, kW, padH, padW, groups);

    return output;
}
"""

cpp_source = r"""
torch::Tensor fused_conv_bn_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                      torch::Tensor bn_gamma, torch::Tensor bn_beta, torch::Tensor bn_mean, torch::Tensor bn_var,
                                      int kH, int kW, int padH, int padW, int groups);
torch::Tensor fused_conv_bn_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 torch::Tensor bn_gamma, torch::Tensor bn_beta, torch::Tensor bn_mean, torch::Tensor bn_var,
                                 int kH, int kW, int padH, int padW, int groups);
"""

# Compile inline CUDA extensions
fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_conv_bn_relu_cuda", "fused_conv_bn_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""]
)


class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super(ChannelShuffle, self).__init__()
        self.groups = groups
    
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        channels_per_group = channels // self.groups
        x = x.view(batch_size, self.groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        return x


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super(ModelNew, self).__init__()
        
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shuffle = ChannelShuffle(groups)
        
        self.in_ch = in_channels
        self.out_ch = out_channels
        self.groups = groups
        self.mid_ch = mid_channels
        
        if in_channels == out_channels:
            self.shortcut = None
        else:
            self.shortcut_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.shortcut_bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        # Fuse Conv1 + BN1 + ReLU
        out = fused_ops.fused_conv_bn_relu_cuda(
            x, self.conv1.weight,
            torch.zeros_like(self.bn1.weight),
            self.bn1.weight, self.bn1.bias,
            self.bn1.running_mean, self.bn1.running_var,
            1, 1, 0, 0, self.groups)
        
        out = self.shuffle(out)
        
        # Fuse Conv2 + BN2 (Depthwise)
        out = fused_ops.fused_conv_bn_cuda(
            out, self.conv2.weight,
            torch.zeros_like(self.bn2.weight),
            self.bn2.weight, self.bn2.bias,
            self.bn2.running_mean, self.bn2.running_var,
            3, 3, 1, 1, self.mid_ch)
        
        # Fuse Conv3 + BN3 + ReLU
        out = fused_ops.fused_conv_bn_relu_cuda(
            out, self.conv3.weight,
            torch.zeros_like(self.bn3.weight),
            self.bn3.weight, self.bn3.bias,
            self.bn3.running_mean, self.bn3.running_var,
            1, 1, 0, 0, self.groups)
        
        # Shortcut fusion (Identity or Conv+BN)
        if self.shortcut is None:
            shortcut = x
        else:
            shortcut = fused_ops.fused_conv_bn_cuda(
                x, self.shortcut_conv.weight,
                torch.zeros_like(self.shortcut_bn.weight),
                self.shortcut_bn.weight, self.shortcut_bn.bias,
                self.shortcut_bn.running_mean, self.shortcut_bn.running_var,
                1, 1, 0, 0, 1)
        
        out = out + shortcut
        return out