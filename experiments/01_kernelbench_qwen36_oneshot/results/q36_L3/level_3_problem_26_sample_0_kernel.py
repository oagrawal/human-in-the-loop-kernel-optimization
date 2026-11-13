import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CUDA Sources
cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_conv_bn_3x3_kernel(float* out, const float* x, const float* w, const float* b, 
                                         int N, int C_in, int C_out, int H, int W, int groups, bool use_relu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    if (idx >= total) return;

    int w_idx = idx % W;
    int h_idx = (idx / W) % H;
    int c_out_idx = (idx / (W * H)) % C_out;
    int n_idx = idx / (W * H * C_out);

    int K = C_in / groups;
    int group_idx = c_out_idx / K;
    int c_in_start = group_idx * groups;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int c_in = c_in_start + k;
        for (int dh = -1; dh <= 1; ++dh) {
            for (int dw = -1; dw <= 1; ++dw) {
                int h_in = h_idx + dh;
                int w_in = w_idx + dw;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int x_idx = n_idx * C_in * H * W + c_in * H * W + h_in * W + w_in;
                    int w_idx_kernel = c_out_idx * K * 9 + k * 9 + (dh + 1) * 3 + (dw + 1);
                    sum += w[w_idx_kernel] * x[x_idx];
                }
            }
        }
    }
    if (b) {
        sum += b[c_out_idx];
    }
    if (use_relu) {
        sum = max(0.0f, sum);
    }
    out[idx] = sum;
}

__global__ void fused_conv_bn_1x1_kernel(float* out, const float* x, const float* w, const float* b, 
                                         int N, int C_in, int C_out, int H, int W, int groups, bool use_relu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H * W;
    if (idx >= total) return;

    int w_idx = idx % W;
    int h_idx = (idx / W) % H;
    int c_out_idx = (idx / (W * H)) % C_out;
    int n_idx = idx / (W * H * C_out);

    int K = C_in / groups;
    int group_idx = c_out_idx / K;
    int c_in_start = group_idx * groups;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int c_in = c_in_start + k;
        int x_idx = n_idx * C_in * H * W + c_in * H * W + h_idx * W + w_idx;
        int w_idx_kernel = c_out_idx * K + k;
        sum += w[w_idx_kernel] * x[x_idx];
    }
    if (b) {
        sum += b[c_out_idx];
    }
    if (use_relu) {
        sum = max(0.0f, sum);
    }
    out[idx] = sum;
}

__global__ void channel_shuffle_kernel(float* out, const float* x, int N, int C, int H, int W, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H * W;
    if (idx >= total) return;

    int w_idx = idx % W;
    int h_idx = (idx / W) % H;
    int c_new = (idx / (W * H)) % C;
    int n_idx = idx / (W * H * C);

    int K = C / groups;
    int k = c_new / groups;
    int g = c_new % groups;
    int c_old = g * K + k;

    int x_idx = n_idx * C * H * W + c_old * H * W + h_idx * W + w_idx;
    out[idx] = x[x_idx];
}

__global__ void add_kernel(float* out, const float* a, const float* b, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor fused_conv_bn_3x3_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                     torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var,
                                     int groups, bool use_relu) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = weight.size(0);
    
    auto out = torch::zeros({N, C_out, H, W}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (N * C_out * H * W + block_size - 1) / block_size;
    
    float* b_ptr = bias.data_ptr<float>();
    
    fused_conv_bn_3x3_kernel<<<num_blocks, block_size>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), weight.data_ptr<float>(), b_ptr,
        N, C_in, C_out, H, W, groups, use_relu
    );
    
    return out;
}

torch::Tensor fused_conv_bn_1x1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                     torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var,
                                     int groups, bool use_relu) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = weight.size(0);
    
    auto out = torch::zeros({N, C_out, H, W}, x.options());
    
    const int block_size = 256;
    const int num_blocks = (N * C_out * H * W + block_size - 1) / block_size;
    
    float* b_ptr = bias.data_ptr<float>();
    
    fused_conv_bn_1x1_kernel<<<num_blocks, block_size>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), weight.data_ptr<float>(), b_ptr,
        N, C_in, C_out, H, W, groups, use_relu
    );
    
    return out;
}

torch::Tensor channel_shuffle_cuda(torch::Tensor x, int groups) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    
    auto out = torch::empty_like(x);
    
    const int block_size = 256;
    const int num_blocks = (N * C * H * W + block_size - 1) / block_size;
    
    channel_shuffle_kernel<<<num_blocks, block_size>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), N, C, H, W, groups
    );
    
    return out;
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::empty_like(a);
    
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;
    
    add_kernel<<<num_blocks, block_size>>>(
        out.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), size
    );
    
    return out;
}
"""

cpp_sources = """
torch::Tensor fused_conv_bn_3x3_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                     torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var,
                                     int groups, bool use_relu);
torch::Tensor fused_conv_bn_1x1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, 
                                     torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var,
                                     int groups, bool use_relu);
torch::Tensor channel_shuffle_cuda(torch::Tensor x, int groups);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_conv_bn_3x3_cuda", "fused_conv_bn_1x1_cuda", "channel_shuffle_cuda", "add_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class FusedConvBN3x3(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, bias=True, use_relu=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.bias = bias
        self.use_relu = use_relu
        
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, 3, 3))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_buffer('bias_param', torch.zeros(out_channels))
            
        self.gamma = nn.Parameter(torch.ones(out_channels))
        self.beta = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer('running_mean', torch.zeros(out_channels))
        self.register_buffer('running_var', torch.ones(out_channels))
        
    def forward(self, x):
        eps = 1e-5
        scale = self.gamma / torch.sqrt(self.running_var + eps)
        shift = self.beta - self.running_mean * scale
        
        w_fused = self.weight * scale.view(-1, 1, 1, 1)
        b_fused = self.bias_param + shift
        
        w_fused = w_fused.contiguous()
        b_fused = b_fused.contiguous()
        
        return custom_ops.fused_conv_bn_3x3_cuda(x, w_fused, b_fused, self.gamma, self.beta, self.running_mean, self.running_var, self.groups, self.use_relu)

class FusedConvBN1x1(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, bias=True, use_relu=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.bias = bias
        self.use_relu = use_relu
        
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, 1, 1))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_buffer('bias_param', torch.zeros(out_channels))
            
        self.gamma = nn.Parameter(torch.ones(out_channels))
        self.beta = nn.Parameter(torch.zeros(out_channels))
        self.register_buffer('running_mean', torch.zeros(out_channels))
        self.register_buffer('running_var', torch.ones(out_channels))
        
    def forward(self, x):
        eps = 1e-5
        scale = self.gamma / torch.sqrt(self.running_var + eps)
        shift = self.beta - self.running_mean * scale
        
        w_fused = self.weight * scale.view(-1, 1, 1, 1)
        b_fused = self.bias_param + shift
        
        w_fused = w_fused.contiguous()
        b_fused = b_fused.contiguous()
        
        return custom_ops.fused_conv_bn_1x1_cuda(x, w_fused, b_fused, self.gamma, self.beta, self.running_mean, self.running_var, self.groups, self.use_relu)

class ChannelShuffleCUDA(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
    
    def forward(self, x):
        return custom_ops.channel_shuffle_cuda(x, self.groups)

class FusedAdd(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, y):
        return custom_ops.add_cuda(x, y)

class ShuffleNetUnitNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super().__init__()
        
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        
        # First 1x1 group convolution
        self.conv1 = FusedConvBN1x1(in_channels, mid_channels, groups=groups, bias=False, use_relu=True)
        
        # Depthwise 3x3 convolution
        self.conv2 = FusedConvBN3x3(mid_channels, mid_channels, groups=mid_channels, bias=False, use_relu=False)
        
        # Second 1x1 group convolution
        self.conv3 = FusedConvBN1x1(mid_channels, out_channels, groups=groups, bias=False, use_relu=True)
        
        # Shuffle operation
        self.shuffle = ChannelShuffleCUDA(groups)
        
        # Shortcut connection
        if in_channels == out_channels:
            self.shortcut = None
        else:
            self.shortcut = FusedConvBN1x1(in_channels, out_channels, groups=1, bias=False, use_relu=False)
        
        self.add = FusedAdd()
    
    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.shuffle(out)
        out = self.conv3(out)
        
        if self.shortcut is None:
            out = self.add(out, x)
        else:
            shortcut_out = self.shortcut(x)
            out = self.add(out, shortcut_out)
            
        return out

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, groups=3, stages_repeats=[3, 7, 3], stages_out_channels=[24, 240, 480, 960]):
        super().__init__()
        
        self.conv1 = FusedConvBN3x3(3, stages_out_channels[0], groups=1, bias=False, use_relu=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.stage2 = self._make_stage(stages_out_channels[0], stages_out_channels[1], stages_repeats[0], groups)
        self.stage3 = self._make_stage(stages_out_channels[1], stages_out_channels[2], stages_repeats[1], groups)
        self.stage4 = self._make_stage(stages_out_channels[2], stages_out_channels[3], stages_repeats[2], groups)
        
        self.conv5 = FusedConvBN1x1(stages_out_channels[3], 1024, groups=1, bias=False, use_relu=True)
        
        self.fc = nn.Linear(1024, num_classes)
    
    def _make_stage(self, in_channels, out_channels, repeats, groups):
        layers = []
        layers.append(ShuffleNetUnitNew(in_channels, out_channels, groups))
        for _ in range(1, repeats):
            layers.append(ShuffleNetUnitNew(out_channels, out_channels, groups))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        
        x = self.conv5(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x