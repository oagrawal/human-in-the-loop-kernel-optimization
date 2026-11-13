import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_post_conv_kernel(const float* __restrict__ x, const float* __restrict__ bias, float* __restrict__ out, int B, int C, int D, int H, int W, float divisor, int pool_size) {
    int b = blockIdx.x;
    if (b >= B) return;

    int D2 = (D + pool_size - 1) / pool_size;
    int H2 = (H + pool_size - 1) / pool_size;
    int W2 = (W + pool_size - 1) / pool_size;
    int spatial_size = D2 * H2 * W2;

    int stride_b = C * D * H * W;
    int stride_c = D * H * W;
    int stride_d = H * W;
    int stride_h = W;
    int stride_w = 1;

    float batch_sum = 0.0f;

    for (int c = 0; c < C; ++c) {
        float spatial_sum = 0.0f;
        for (int d2 = 0; d2 < D2; ++d2) {
            int d_base = d2 * pool_size * stride_d;
            for (int h2 = 0; h2 < H2; ++h2) {
                int h_base = h2 * pool_size * stride_h;
                for (int w2 = 0; w2 < W2; ++w2) {
                    int w_base = w2 * pool_size * stride_w;
                    float max_val = -1e30f;
                    for (int p_d = 0; p_d < pool_size; ++p_d) {
                        int d_off = d_base + p_d * stride_d;
                        for (int p_h = 0; p_h < pool_size; ++p_h) {
                            int h_off = h_base + p_h * stride_h;
                            for (int p_w = 0; p_w < pool_size; ++p_w) {
                                int idx = b * stride_b + c * stride_c + d_off + h_off + w_base + p_w;
                                float val = x[idx] / divisor;
                                if (val > max_val) max_val = val;
                            }
                        }
                    }
                    spatial_sum += max_val;
                }
            }
        }
        batch_sum += (spatial_sum / (float)spatial_size) + bias[c];
    }
    out[b] = batch_sum;
}

torch::Tensor fused_post_conv_cuda(torch::Tensor x, torch::Tensor bias, float divisor, int pool_size) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);

    auto out = torch::empty({B}, x.options());
    int block_size = 256;
    int num_blocks = (B + block_size - 1) / block_size;

    fused_post_conv_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        B, C, D, H, W, divisor, pool_size
    );
    return out;
}
"""

cpp_source = "torch::Tensor fused_post_conv_cuda(torch::Tensor x, torch::Tensor bias, float divisor, int pool_size);"

fused_post_conv = load_inline(
    name="fused_post_conv",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_post_conv_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.pool_size = pool_size
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        x = self.conv(x)
        out = fused_post_conv.fused_post_conv_cuda(x, self.bias.view(-1), float(self.divisor), int(self.pool_size))
        return out.view(-1, 1, 1, 1)