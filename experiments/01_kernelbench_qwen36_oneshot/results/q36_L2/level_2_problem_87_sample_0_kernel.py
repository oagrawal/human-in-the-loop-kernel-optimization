import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

fused_conv_sub_mish_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_conv_sub_mish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int N, int C_in, int C_out, int K, int H, int W,
    float sub1, float sub2) 
{
    int H_out = H - K + 1;
    int W_out = W - K + 1;
    int total_out = N * C_out * H_out * W_out;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;
    
    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int h_in = h_out + kh;
                int w_in = w_out + kw;
                int x_idx = ((n * C_in + c_in) * H + h_in) * W + w_in;
                int w_idx = ((c_out * C_in + c_in) * K + kh) * K + kw;
                sum += x[x_idx] * weight[w_idx];
            }
        }
    }
    
    if (bias) {
        sum += bias[c_out];
    }
    
    sum -= sub1;
    sum -= sub2;
    
    // Mish activation: x * tanh(softplus(x))
    float sp;
    if (sum > 20.0f) {
        sp = sum;
    } else if (sum < -20.0f) {
        sp = expf(sum);
    } else {
        sp = log1pf(expf(sum));
    }
    float mish = sum * tanhf(sp);
    
    out[idx] = mish;
}

torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_size,
    float sub1,
    float sub2) 
{
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = weight.size(0);
    auto K = kernel_size;
    
    auto H_out = H - K + 1;
    auto W_out = W - K + 1;
    
    auto out = torch::zeros({N, C_out, H_out, W_out}, x.options());
    
    const int block_size = 256;
    int total_out = N * C_out * H_out * W_out;
    int num_blocks = (total_out + block_size - 1) / block_size;
    
    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;
    
    fused_conv_sub_mish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        out.data_ptr<float>(),
        N, C_in, C_out, K, H, W, sub1, sub2
    );
    
    return out;
}
"""

fused_conv_sub_mish_cpp_source = (
    "torch::Tensor fused_conv_sub_mish_cuda("
    "torch::Tensor x, torch::Tensor weight, torch::Tensor bias,"
    "int64_t kernel_size, float sub1, float sub2);"
)

fused_conv_sub_mish = load_inline(
    name="fused_conv_sub_mish",
    cpp_sources=fused_conv_sub_mish_cpp_source,
    cuda_sources=fused_conv_sub_mish_source,
    functions=["fused_conv_sub_mish_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2
        self.fused_op = fused_conv_sub_mish

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias if self.conv.bias is not None else torch.empty(0, dtype=torch.float32, device=x.device)
        return self.fused_op.fused_conv_sub_mish_cuda(
            x, weight, bias, self.conv.kernel_size[0], 
            self.subtract_value_1, self.subtract_value_2
        )