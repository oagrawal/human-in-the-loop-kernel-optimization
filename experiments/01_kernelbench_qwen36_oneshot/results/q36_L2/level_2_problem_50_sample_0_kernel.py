import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_pool_scale_bias_scale_kernel(
    const float* x,
    float* y,
    const float* bias,
    float scale1,
    float scale2,
    int B, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * D_out * H_out * W_out;
    if (idx >= total) return;

    int out_stride_b = C * D_out * H_out * W_out;
    int out_stride_c = D_out * H_out * W_out;
    int out_stride_d = H_out * W_out;
    int out_stride_h = W_out;

    int b = idx / out_stride_b;
    int rem = idx % out_stride_b;
    int c = rem / out_stride_c;
    rem %= out_stride_c;
    int d = rem / out_stride_d;
    rem %= out_stride_d;
    int h = rem / out_stride_h;
    int w = rem % out_stride_h;

    float sum = 0.0f;
    for (int dd = 0; dd < 2; ++dd) {
        for (int hh = 0; hh < 2; ++hh) {
            for (int ww = 0; ww < 2; ++ww) {
                int in_d = d * 2 + dd;
                int in_h = h * 2 + hh;
                int in_w = w * 2 + ww;
                int in_idx = ((b * C + c) * D_in + in_d) * H_in * W_in + in_h * W_in + in_w;
                sum += x[in_idx];
            }
        }
    }

    float pool_val = sum / 8.0f;
    float val = pool_val * scale1 + bias[c];
    y[idx] = val * scale2;
}

torch::Tensor fused_pool_scale_bias_scale_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    float scale1,
    float scale2) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be FP32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be FP32");

    auto B = x.size(0);
    auto C = x.size(1);
    auto D_in = x.size(2);
    auto H_in = x.size(3);
    auto W_in = x.size(4);

    auto D_out = D_in / 2;
    auto H_out = H_in / 2;
    auto W_out = W_in / 2;

    auto y = torch::empty({B, C, D_out, H_out, W_out}, x.options());

    const int block_size = 256;
    const int total_elements = B * C * D_out * H_out * W_out;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_pool_scale_bias_scale_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale1,
        scale2,
        B, C, D_in, H_in, W_in,
        D_out, H_out, W_out
    );

    return y;
}
"""

fused_ops_cpp_source = (
    "torch::Tensor fused_pool_scale_bias_scale_cuda(torch::Tensor x, torch::Tensor bias, float scale1, float scale2);"
)

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_pool_scale_bias_scale_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale1 = 0.5
scale2 = 1.0
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        x = self.conv_transpose(x)
        # Fused kernel replaces: x * scale1 -> AvgPool3d(k=2) -> + bias -> * scale2
        x = fused_ops.fused_pool_scale_bias_scale_cuda(x, self.bias, self.scale1.item(), self.scale2.item())
        return x