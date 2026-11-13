import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void max_pool3d_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int k, int stride) {
    int out_D = (D - k) / stride + 1;
    int out_H = (H - k) / stride + 1;
    int out_W = (W - k) / stride + 1;
    int total = N * C * out_D * out_H * out_W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    
    int w = idx % out_W;
    int h = (idx / out_W) % out_H;
    int d = (idx / (out_W * out_H)) % out_D;
    int c = (idx / (out_W * out_H * out_D)) % C;
    int n = idx / (out_W * out_H * out_D * C);
    
    float max_val = -1e38f;
    for (int ki = 0; ki < k; ++ki) {
        for (int kj = 0; kj < k; ++kj) {
            for (int kk = 0; kk < k; ++kk) {
                int src_d = d * stride + ki;
                int src_h = h * stride + kj;
                int src_w = w * stride + kk;
                float val = input[n * C * D * H * W + c * D * H * W + src_d * H * W + src_h * W + src_w];
                if (val > max_val) max_val = val;
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int k, int stride) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);
    
    auto out_D = (D - k) / stride + 1;
    auto out_H = (H - k) / stride + 1;
    auto out_W = (W - k) / stride + 1;
    auto out = torch::zeros({N, C, out_D, out_H, out_W}, input.options());
    
    const int block_size = 256;
    int total = N * C * out_D * out_H * out_W;
    int num_blocks = (total + block_size - 1) / block_size;
    
    max_pool3d_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), N, C, D, H, W, k, stride);
    return out;
}

__global__ void fused_pool_sum_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int k, int stride) {
    int out_D = (D - k) / stride + 1;
    int out_H = (H - k) / stride + 1;
    int out_W = (W - k) / stride + 1;
    int total = N * 1 * out_D * out_H * out_W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    
    int w = idx % out_W;
    int h = (idx / out_W) % out_H;
    int d = (idx / (out_W * out_H)) % out_D;
    int n = idx / (out_W * out_H * out_D);
    
    float sum_val = 0.0f;
    for (int c = 0; c < C; ++c) {
        float max_val = -1e38f;
        for (int ki = 0; ki < k; ++ki) {
            for (int kj = 0; kj < k; ++kj) {
                for (int kk = 0; kk < k; ++kk) {
                    int src_d = d * stride + ki;
                    int src_h = h * stride + kj;
                    int src_w = w * stride + kk;
                    float val = input[n * C * D * H * W + c * D * H * W + src_d * H * W + src_h * W + src_w];
                    if (val > max_val) max_val = val;
                }
            }
        }
        sum_val += max_val;
    }
    output[idx] = sum_val;
}

torch::Tensor fused_pool_sum_cuda(torch::Tensor input, int k, int stride) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);
    
    auto out_D = (D - k) / stride + 1;
    auto out_H = (H - k) / stride + 1;
    auto out_W = (W - k) / stride + 1;
    auto out = torch::zeros({N, 1, out_D, out_H, out_W}, input.options());
    
    const int block_size = 256;
    int total = N * 1 * out_D * out_H * out_W;
    int num_blocks = (total + block_size - 1) / block_size;
    
    fused_pool_sum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), N, C, D, H, W, k, stride);
    return out;
}
"""

cpp_source = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int k, int stride);
torch::Tensor fused_pool_sum_cuda(torch::Tensor input, int k, int stride);
"""

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["max_pool3d_cuda", "fused_pool_sum_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.pool1 = custom_ops
        self.pool2 = custom_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.pool1.max_pool3d_cuda(x, 2, 2)
        x = self.pool2.fused_pool_sum_cuda(x, 3, 3)
        return x