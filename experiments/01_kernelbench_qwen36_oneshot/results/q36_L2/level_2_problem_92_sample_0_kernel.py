import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_postconv_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_postconv_kernel(const float* x_norm, const float* x_conv, float* out, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * H * W;
    if (idx >= total_elements) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float max_val = -1e30f;
    float sum_exp = 0.0f;

    int stride_c = H * W;
    int base_idx = b * C * stride_c + h * W + w;

    for (int c = 0; c < C; ++c) {
        float x_n = x_norm[base_idx + c * stride_c];
        float x_c = x_conv[base_idx + c * stride_c];

        float t = tanhf(x_n);
        // HardSwish: t * min(1, max(0, t + 3)) / 6
        float hs = t * fminf(1.0f, fmaxf(0.0f, t + 3.0f)) / 6.0f;

        float val = x_c + hs;

        // Numerically stable LogSumExp accumulation
        if (val > max_val) {
            sum_exp = sum_exp * expf(max_val - val) + 1.0f;
            max_val = val;
        } else {
            sum_exp += expf(val - max_val);
        }
    }

    out[idx] = logf(sum_exp) + max_val;
}

torch::Tensor fused_postconv_cuda(torch::Tensor x_norm, torch::Tensor x_conv) {
    auto B = x_norm.size(0);
    auto C = x_norm.size(1);
    auto H = x_norm.size(2);
    auto W = x_norm.size(3);
    auto out = torch::empty({B, 1, H, W}, x_norm.options());

    const int block_size = 256;
    const int num_elements = B * H * W;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    fused_postconv_kernel<<<num_blocks, block_size>>>(
        x_norm.data_ptr<float>(),
        x_conv.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, H, W
    );
    return out;
}
"""

fused_postconv_cpp_source = "#include <torch/extension.h>\ntorch::Tensor fused_postconv_cuda(torch::Tensor x_norm, torch::Tensor x_conv);"

fused_postconv = load_inline(
    name="fused_postconv",
    cpp_sources=fused_postconv_cpp_source,
    cuda_sources=fused_postconv_source,
    functions=["fused_postconv_cuda"],
    verbose=True,
    extra_cflags=["-O2"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.fused = fused_postconv

    def forward(self, x):
        x_conv = self.conv(x)
        x_norm = self.group_norm(x_conv)
        return self.fused.fused_postconv_cuda(x_norm, x_conv)