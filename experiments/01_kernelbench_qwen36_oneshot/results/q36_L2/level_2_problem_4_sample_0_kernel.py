import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_conv_mish_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ float softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ float mish(float x) {
    return x * tanhf(softplus(x));
}

__global__ void fused_conv_mish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_in * W_in;
    if (idx >= total_elements) return;

    int w_in = idx % W_in;
    int h = (idx / W_in) % H_in;
    int c_out = (idx / (W_in * H_in)) % C_out;
    int n = idx / (W_in * H_in * C_out);

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int h_in = h + kh - 1;
                int w_in_in = w_in + kw - 1;
                if (h_in >= 0 && h_in < H_in && w_in_in >= 0 && w_in_in < W_in) {
                    int x_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in_in;
                    int w_idx = c_out * C_in * K * K + c_in * K * K + kh * K + kw;
                    sum += x[x_idx] * w[w_idx];
                }
            }
        }
    }
    sum += b[c_out];
    sum = mish(mish(sum));
    out[idx] = sum;
}

torch::Tensor fused_conv_mish_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H_in = x.size(2);
    auto W_in = x.size(3);
    auto C_out = w.size(0);
    auto K = w.size(2);

    auto out = torch::zeros({N, C_out, H_in, W_in}, x.options());

    const int block_size = 256;
    int total_elements = N * C_out * H_in * W_in;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_mish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K
    );

    return out;
}
"""

fused_conv_mish_cpp_source = (
    "torch::Tensor fused_conv_mish_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b);"
)

fused_conv_mish = load_inline(
    name="fused_conv_mish",
    cpp_sources=fused_conv_mish_cpp_source,
    cuda_sources=fused_conv_mish_source,
    functions=["fused_conv_mish_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_conv_mish.fused_conv_mish_cuda(x, self.conv.weight, self.conv.bias)

def get_inputs():
    return [torch.rand(64, 64, 256, 256).cuda()]

def get_init_inputs():
    return [64, 128, 3]