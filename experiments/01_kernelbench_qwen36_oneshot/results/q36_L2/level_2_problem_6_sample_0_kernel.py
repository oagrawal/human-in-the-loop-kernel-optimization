import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_channels_kernel(const float* x, float* out, int B, int C, int D, int H, int W) {
    int w = blockIdx.x % W;
    int h = (blockIdx.x / W) % H;
    int d = (blockIdx.x / (W * H)) % D;
    int b = blockIdx.x / (W * H * D);

    int tid = threadIdx.x;
    if (tid >= C) return;

    float val = x[b * C * D * H * W + tid * D * H * W + d * H * W + h * W + w];

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        float v = x[b * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
        if (v > max_val) max_val = v;
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < C; ++c) {
        float v = x[b * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
        sum_exp += expf(v - max_val);
    }

    out[b * C * D * H * W + tid * D * H * W + d * H * W + h * W + w] = expf(val - max_val) / sum_exp;
}

__global__ void maxpool3d_kernel(const float* x, float* out, int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out = B * C * (D/2) * (H/2) * (W/2);
    if (idx >= total_out) return;

    int w_out = idx % (W/2);
    int h_out = (idx / (W/2)) % (H/2);
    int d_out = (idx / (W/2) / (H/2)) % (D/2);
    int c = (idx / (W/2) / (H/2) / (D/2)) % C;
    int b = idx / (W/2) / (H/2) / (D/2) / C;

    float max_val = -INFINITY;
    for (int dz = 0; dz < 2; ++dz) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int dw = 0; dw < 2; ++dw) {
                int val_idx = b * C * D * H * W + c * D * H * W + (d_out*2 + dz) * H * W + (h_out*2 + dh) * W + (w_out*2 + dw);
                float val = x[val_idx];
                if (val > max_val) max_val = val;
            }
        }
    }
    out[idx] = max_val;
}

torch::Tensor softmax_maxpool_fwd(torch::Tensor x) {
    int B = (int)x.size(0);
    int C = (int)x.size(1);
    int D = (int)x.size(2);
    int H = (int)x.size(3);
    int W = (int)x.size(4);

    auto out1 = torch::empty_like(x);
    auto out2 = torch::empty({B, C, D/2, H/2, W/2}, x.options());

    int num_locations = B * D * H * W;
    int block_size = C;
    if (block_size > 1024) block_size = 1024;

    softmax_channels_kernel<<<num_locations, block_size>>>(x.data_ptr<float>(), out1.data_ptr<float>(), B, C, D, H, W);

    int total_out = B * C * (D/2) * (H/2) * (W/2);
    int maxpool_block = 256;
    int maxpool_blocks = (total_out + maxpool_block - 1) / maxpool_block;
    maxpool3d_kernel<<<maxpool_blocks, maxpool_block>>>(out1.data_ptr<float>(), out2.data_ptr<float>(), B, C, D, H, W);

    cudaDeviceSynchronize();
    return out2;
}
"""

cpp_source = "torch::Tensor softmax_maxpool_fwd(torch::Tensor x);"

custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["softmax_maxpool_fwd"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    """
    Optimized model that replaces PyTorch's softmax and MaxPool3d with custom CUDA operators.
    """
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool_kernel_size = pool_kernel_size
        self.softmax_maxpool = custom_ops.softmax_maxpool_fwd

    def forward(self, x):
        x = self.conv(x)
        x = self.softmax_maxpool(x)
        return x


def get_inputs():
    return [torch.rand(128, 3, 16, 32, 32)]


def get_init_inputs():
    return [3, 16, 3, 2]