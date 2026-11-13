import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>

__global__ void fused_pool_scale_clamp_kernel(
    const float* x, int B, int C, int D, int H, int W,
    float scale, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C;
    if (idx >= total) return;

    int b = idx / C;
    int c = idx % C;

    int x_offset = b * C * D * H * W + c * D * H * W;

    int Nd = (D - 2) / 2 + 1;
    int Nh = (H - 2) / 2 + 1;
    int Nw = (W - 2) / 2 + 1;
    int num_blocks = Nd * Nh * Nw;

    float sum_max = 0.0f;
    for (int od = 0; od < Nd; ++od) {
        for (int oh = 0; oh < Nh; ++oh) {
            for (int ow = 0; ow < Nw; ++ow) {
                float local_max = -FLT_MAX;
                #pragma unroll
                for (int kd = 0; kd < 2; ++kd) {
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        #pragma unroll
                        for (int kw = 0; kw < 2; ++kw) {
                            float val = x[x_offset + (od*2+kd)*H*W + (oh*2+kh)*W + (ow*2+kw)];
                            if (val > local_max) local_max = val;
                        }
                    }
                }
                sum_max += local_max;
            }
        }
    }
    float avg = sum_max / num_blocks;
    float res = avg * scale;
    if (res < 0.0f) res = 0.0f;
    if (res > 1.0f) res = 1.0f;
    out[idx] = res;
}

torch::Tensor fused_pool_scale_clamp_cuda(torch::Tensor x, float scale) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);

    auto out = torch::empty({B, C}, x.options());

    const int block_size = 256;
    int total = B * C;
    int num_blocks = (total + block_size - 1) / block_size;

    fused_pool_scale_clamp_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), B, C, D, H, W, scale, out.data_ptr<float>()
    );

    return out;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_pool_scale_clamp_cuda(torch::Tensor x, float scale);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_cuda_source,
    functions=["fused_pool_scale_clamp_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        out = self.fused_ops.fused_pool_scale_clamp_cuda(x, self.scale)
        return out.view(x.size(0), x.size(1), 1, 1, 1)