import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void conv_bn_scale_kernel(
    const float* x,
    const float* w,
    const float* b,
    const float* bn_gamma,
    const float* bn_beta,
    const float* bn_mean,
    const float* bn_var,
    float scale,
    float* out,
    int N,
    int Cin,
    int Cout,
    int H,
    int W,
    int K,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * Cout * H_out * W_out;

    if (idx >= total_elements) return;

    // Decode indices for output tensor layout (N, Cout, H_out, W_out)
    int remaining = idx;
    int w_out = remaining % W_out;
    remaining /= W_out;
    int h_out = remaining % H_out;
    remaining /= H_out;
    int c_out = remaining % Cout;
    int n = remaining / Cout;

    // Convolution computation
    float sum = 0.0f;
    int half_k = K / 2;
    
    // Iterate over input channels and kernel spatial dimensions
    for (int c_in = 0; c_in < Cin; ++c_in) {
        for (int dy = 0; dy < K; ++dy) {
            for (int dx = 0; dx < K; ++dx) {
                int iy = h_out + dy - half_k;
                int ix = w_out + dx - half_k;

                // Boundary check for input image (padding is 0)
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    // x is in NCHW format: N, Cin, H, W
                    // w is in OC, IC, K, K format
                    float x_val = x[n * Cin * H * W + c_in * H * W + iy * W + ix];
                    float w_val = w[c_out * Cin * K * K + c_in * K * K + dy * K + dx];
                    sum += x_val * w_val;
                }
            }
        }
    }

    // Add bias
    sum += b[c_out];

    // Batch Normalization: (x - mean) / sqrt(var + eps) * gamma + beta
    // eps = 1e-5 as per default PyTorch BatchNorm
    float mean = bn_mean[c_out];
    float var = bn_var[c_out];
    float inv_std = rsqrtf(var + 1e-5f);
    float bn_out = (sum - mean) * inv_std;
    bn_out = bn_out * bn_gamma[c_out] + bn_beta[c_out];

    // Scaling factor
    bn_out = bn_out * scale;

    // Write to output tensor
    out[n * Cout * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out] = bn_out;
}

torch::Tensor conv_bn_scale_cuda(
    torch::Tensor x,
    torch::Tensor w,
    torch::Tensor b,
    torch::Tensor bn_gamma,
    torch::Tensor bn_beta,
    torch::Tensor bn_mean,
    torch::Tensor bn_var,
    float scale
) {
    auto N = x.size(0);
    auto Cin = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto Cout = w.size(0);
    auto K = w.size(2);
    
    // Conv2d with kernel_size K and padding 0 produces output size H - K + 1
    auto H_out = H - K + 1;
    auto W_out = W - K + 1;

    auto out = torch::zeros({N, Cout, H_out, W_out}, x.options());

    const int block_size = 256;
    int total_elements = N * Cout * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_bn_scale_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        bn_gamma.data_ptr<float>(),
        bn_beta.data_ptr<float>(),
        bn_mean.data_ptr<float>(),
        bn_var.data_ptr<float>(),
        scale,
        out.data_ptr<float>(),
        N, Cin, Cout, H, W, K, H_out, W_out
    );

    return out;
}
"""

cpp_source = "torch::Tensor conv_bn_scale_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor bn_gamma, torch::Tensor bn_beta, torch::Tensor bn_mean, torch::Tensor bn_var, float scale);"

# Compile the inline CUDA code
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_bn_scale_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.scaling_factor = scaling_factor
        
        # Initialize weights to match nn.Conv2d and nn.BatchNorm2d default initialization
        # Conv2d uses Kaiming uniform initialization
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.conv_weight, a=math.sqrt(5))
        
        # Conv2d bias
        self.conv_bias = nn.Parameter(torch.zeros(out_channels))
        
        # BatchNorm2d affine parameters
        self.bn_gamma = nn.Parameter(torch.ones(out_channels))
        self.bn_beta = nn.Parameter(torch.zeros(out_channels))
        
        # BatchNorm2d running statistics (used in inference mode)
        self.register_buffer('bn_running_mean', torch.zeros(out_channels))
        self.register_buffer('bn_running_var', torch.ones(out_channels))

    def forward(self, x):
        # Call the fused custom CUDA operator
        return custom_ops.conv_bn_scale_cuda(
            x,
            self.conv_weight,
            self.conv_bias,
            self.bn_gamma,
            self.bn_beta,
            self.bn_running_mean,
            self.bn_running_var,
            self.scaling_factor
        )