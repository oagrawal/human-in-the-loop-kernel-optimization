import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_bn_pool_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_bn_avgpool_kernel(
    const float* x, const float* gamma, const float* beta,
    const float* running_mean, const float* inv_std,
    float* out, int N, int C, int D, int H, int W,
    int D_out, int H_out, int W_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out = N * C * D_out * H_out * W_out;
    if (idx >= total_out) return;

    int w_out = idx % W_out;
    int h_out = (idx / W_out) % H_out;
    int d_out = (idx / (W_out * H_out)) % D_out;
    int c = (idx / (W_out * H_out * D_out)) % C;
    int n = idx / (W_out * H_out * D_out * C);

    float sum = 0.0f;
    int count = 0;
    for (int di = 0; di < 4; ++di) {
        for (int dh = 0; dh < 4; ++dh) {
            for (int dw = 0; dw < 4; ++dw) {
                int d_in = d_out * 4 + di;
                int h_in = h_out * 4 + dh;
                int w_in = w_out * 4 + dw;
                if (d_in < D && h_in < H && w_in < W) {
                    int x_idx = ((n * C + c) * D + d_in) * H * W + h_in * W + w_in;
                    float val = x[x_idx];
                    val = (val - running_mean[c]) * inv_std[c] * gamma[c] + beta[c];
                    sum += val;
                    count++;
                }
            }
        }
    }
    out[idx] = count > 0 ? sum / count : 0.0f;
}

torch::Tensor fused_bn_avgpool_cuda(
    torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor inv_std)
{
    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);
    auto D_out = D / 4;
    auto H_out = H / 4;
    auto W_out = W / 4;
    auto out = torch::empty({N, C, D_out, H_out, W_out}, x.options());

    const int block_size = 256;
    const int num_elements = N * C * D_out * H_out * W_out;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    fused_bn_avgpool_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), inv_std.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, D, H, W, D_out, H_out, W_out
    );
    return out;
}
"""

fused_bn_pool_cpp = (
    "torch::Tensor fused_bn_avgpool_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, "
    "torch::Tensor running_mean, torch::Tensor inv_std);"
)

fused_bn_pool = load_inline(
    name="fused_bn_pool",
    cpp_sources=fused_bn_pool_cpp,
    cuda_sources=fused_bn_pool_source,
    functions=["fused_bn_avgpool_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    """
    A model that performs a 3D transposed convolution, followed by a fused 
    Batch Normalization and two Average Pooling layers implemented via custom CUDA.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.fused_bn_pool = fused_bn_pool.fused_bn_avgpool_cuda

    def forward(self, x):
        x = self.conv_transpose(x)
        
        # Precompute inverse standard deviation for BN
        inv_std = torch.rsqrt(self.batch_norm.running_var + self.batch_norm.eps)
        
        # Custom fused operator: BatchNorm3d + two AvgPool3d(kernel_size=2, stride=2)
        # Fused into a single kernel to eliminate intermediate global memory writes/reads
        out = self.fused_bn_pool(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            inv_std
        )
        return out