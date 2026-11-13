import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel definitions
cuda_sources = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

#define EPS 1e-5
#define INF 1e30

__global__ void fused_conv_bn_tanh_kernel(
    const float* x, const float* w, const float* b,
    const float* bn_w, const float* bn_b, const float* bn_rm, const float* bn_rv,
    float* out,
    int N, int C_in, int C_out, int H_in, int W_in, int H_out, int W_out,
    int kH, int kW, int stride, int padding, int groups) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;
    
    int w_idx = idx;
    int w_ = w_idx % W_out; w_idx /= W_out;
    int h_ = w_idx % H_out; w_idx /= H_out;
    int c_ = w_idx % C_out; w_idx /= C_out;
    int n_ = w_idx;
    
    int g = c_ / (C_out / groups);
    int c_out_g = c_ % (C_out / groups);
    int c_in_stride = C_in / groups;
    int c_in_start = g * c_in_stride;
    
    float sum = 0.0f;
    for (int kh = 0; kh < kH; kh++) {
        for (int kw = 0; kw < kW; kw++) {
            int y_in = h_ - kh + padding;
            int x_in = w_ - kw + padding;
            if (y_in >= 0 && y_in < H_in && x_in >= 0 && x_in < W_in) {
                float val = 0.0f;
                for (int c_in_g = 0; c_in_g < c_in_stride; c_in_g++) {
                    int c_in = c_in_start + c_in_g;
                    int w_offset = c_in * (C_out/groups) * kH * kW + c_out_g * kH * kW + kh * kW + kw;
                    val += w[w_offset] * x[n_ * C_in * H_in * W_in + c_in * H_in * W_in + y_in * W_in + x_in];
                }
                sum += val;
            }
        }
    }
    
    if (b) sum += b[c_];
    
    float rm = bn_rm[c_];
    float rv = bn_rv[c_];
    float bn_wt = bn_w[c_];
    float bn_bt = bn_b[c_];
    
    float normalized = (sum - rm) * rsqrtf(rv + EPS);
    float activated = normalized * bn_wt + bn_bt;
    
    out[idx] = tanhf(activated);
}

__global__ void maxpool2d_kernel(
    const float* x, float* out,
    int N, int C, int H_in, int W_in, int H_out, int W_out, int kH, int kW, int stride) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H_out * W_out;
    if (idx >= total) return;
    
    int w_idx = idx;
    int w_ = w_idx % W_out; w_idx /= W_out;
    int h_ = w_idx % H_out; w_idx /= H_out;
    int c_ = w_idx % C; w_idx /= C;
    int n_ = w_idx;
    
    float max_val = -INF;
    for (int kh = 0; kh < kH; kh++) {
        for (int kw = 0; kw < kW; kw++) {
            int y_in = h_ * stride + kh;
            int x_in = w_ * stride + kw;
            if (y_in < H_in && x_in < W_in) {
                float val = x[n_ * C * H_in * W_in + c_ * H_in * W_in + y_in * W_in + x_in];
                if (val > max_val) max_val = val;
            }
        }
    }
    out[idx] = max_val;
}

__global__ void groupnorm_kernel(
    const float* x, const float* w, const float* b,
    const float* gn_mean, const float* gn_var,
    float* out,
    int N, int C, int H, int W, int G) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H * W;
    if (idx >= total) return;
    
    int w_idx = idx;
    int w_ = w_idx % W; w_idx /= W;
    int h_ = w_idx % H; w_idx /= H;
    int c_ = w_idx % C; w_idx /= C;
    int n_ = w_idx;
    
    int g = c_ / (C / G);
    int stride_g = C / G;
    
    float mean = gn_mean[n_ * G + g];
    float var = gn_var[n_ * G + g];
    float inv_std = rsqrtf(var + EPS);
    
    float val = x[idx];
    float normalized = (val - mean) * inv_std;
    out[idx] = normalized * w[c_] + b[c_];
}

torch::Tensor fused_conv_bn_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b,
                                      torch::Tensor bn_w, torch::Tensor bn_b, torch::Tensor bn_rm, torch::Tensor bn_rv,
                                      int N, int C_in, int C_out, int H_in, int W_in, int H_out, int W_out,
                                      int kH, int kW, int stride, int padding, int groups) {
    auto out = torch::empty({N, C_out, H_out, W_out}, x.options());
    const int block_size = 256;
    const int num_blocks = (N * C_out * H_out * W_out + block_size - 1) / block_size;
    
    fused_conv_bn_tanh_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b ? b.data_ptr<float>() : nullptr,
        bn_w.data_ptr<float>(), bn_b.data_ptr<float>(), bn_rm.data_ptr<float>(), bn_rv.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in, H_out, W_out, kH, kW, stride, padding, groups
    );
    return out;
}

torch::Tensor maxpool2d_cuda(torch::Tensor x, int N, int C, int H_in, int W_in, int H_out, int W_out, int kH, int kW, int stride) {
    auto out = torch::empty({N, C, H_out, W_out}, x.options());
    const int block_size = 256;
    const int num_blocks = (N * C * H_out * W_out + block_size - 1) / block_size;
    
    maxpool2d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out, kH, kW, stride
    );
    return out;
}

torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor gn_mean, torch::Tensor gn_var,
                             int N, int C, int H, int W, int G) {
    auto out = torch::empty_like(x);
    const int block_size = 256;
    const int num_blocks = (N * C * H * W + block_size - 1) / block_size;
    
    groupnorm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
        gn_mean.data_ptr<float>(), gn_var.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W, G
    );
    return out;
}
"""

cpp_sources = """
#include <torch/extension.h>

torch::Tensor fused_conv_bn_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b,
                                      torch::Tensor bn_w, torch::Tensor bn_b, torch::Tensor bn_rm, torch::Tensor bn_rv,
                                      int N, int C_in, int C_out, int H_in, int W_in, int H_out, int W_out,
                                      int kH, int kW, int stride, int padding, int groups);

torch::Tensor maxpool2d_cuda(torch::Tensor x, int N, int C, int H_in, int W_in, int H_out, int W_out, int kH, int kW, int stride);

torch::Tensor groupnorm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor gn_mean, torch::Tensor gn_var,
                             int N, int C, int H, int W, int G);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_bn_tanh", &fused_conv_bn_tanh_cuda, "Fused ConvTranspose2d + BatchNorm2d + Tanh");
    m.def("maxpool2d", &maxpool2d_cuda, "MaxPool2d");
    m.def("groupnorm", &groupnorm_cuda, "GroupNorm");
}
"""

# Compile inline CUDA code
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=["fused_conv_bn_tanh", "maxpool2d", "groupnorm"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups) -> None:
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        
        # Initialize parameters to match the original architecture
        self.conv_transpose.weight.data = torch.zeros(out_channels // groups * in_channels, kernel_size, kernel_size)
        self.conv_transpose.bias.data = torch.zeros(out_channels)
        self.batch_norm.weight.data = torch.ones(out_channels)
        self.batch_norm.bias.data = torch.zeros(out_channels)
        self.batch_norm.running_mean.data = torch.zeros(out_channels)
        self.batch_norm.running_var.data = torch.ones(out_channels)
        self.group_norm.weight.data = torch.ones(out_channels)
        self.group_norm.bias.data = torch.zeros(out_channels)
        self.group_norm.running_mean.data = torch.zeros(num_groups)
        self.group_norm.running_var.data = torch.ones(num_groups)

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.conv_transpose.out_channels
        kH = self.conv_transpose.kernel_size[0]
        kW = self.conv_transpose.kernel_size[1]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        groups = self.conv_transpose.groups
        
        # Compute output spatial dimensions for ConvTranspose2d
        H_out = (H_in - 1) * stride - 2 * padding + kH
        W_out = (W_in - 1) * stride - 2 * padding + kW
        
        # Fused ConvTranspose2d + BatchNorm2d + Tanh
        x = custom_ops.fused_conv_bn_tanh(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias,
            self.batch_norm.weight, 
            self.batch_norm.bias, 
            self.batch_norm.running_mean, 
            self.batch_norm.running_var,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            kH, kW, stride, padding, groups
        )
        
        # MaxPool2d
        N, C_out, H_out, W_out = x.shape
        pool_kH = 2
        pool_stride = 2
        H_out_pool = (H_out - pool_kH) // pool_stride + 1
        W_out_pool = (W_out - pool_kH) // pool_stride + 1
        
        x = custom_ops.maxpool2d(
            x, N, C_out, H_out, W_out, H_out_pool, W_out_pool,
            pool_kH, pool_kH, pool_stride
        )
        
        # GroupNorm
        N, C_out, H_out_pool, W_out_pool = x.shape
        num_groups = self.group_norm.num_groups
        gn_mean = self.group_norm.running_mean
        gn_var = self.group_norm.running_var
        
        x = custom_ops.groupnorm(
            x, 
            self.group_norm.weight, 
            self.group_norm.bias, 
            gn_mean, gn_var,
            N, C_out, H_out_pool, W_out_pool, num_groups
        )
        
        return x


def get_inputs():
    batch_size = 512
    in_channels = 64
    out_channels = 128
    height = width = 32
    kernel_size = 5
    stride = 1
    padding = 1
    groups = 8
    num_groups = 8
    
    model = ModelNew(in_channels, out_channels, kernel_size, stride, padding, groups, num_groups)
    model.eval()
    
    x = torch.rand(batch_size, in_channels, height, width)
    
    # Extract parameters for the fused kernels
    conv_w = model.conv_transpose.weight
    conv_b = model.conv_transpose.bias
    bn_w = model.batch_norm.weight
    bn_b = model.batch_norm.bias
    bn_rm = model.batch_norm.running_mean
    bn_rv = model.batch_norm.running_var
    gn_w = model.group_norm.weight
    gn_b = model.group_norm.bias
    gn_rm = model.group_norm.running_mean
    gn_rv = model.group_norm.running_var
    
    return [x, conv_w, conv_b, bn_w, bn_b, bn_rm, bn_rv, gn_w, gn_b, gn_rm, gn_rv]


def get_init_inputs():
    return [64, 128, 5, 1, 1, 8, 8]