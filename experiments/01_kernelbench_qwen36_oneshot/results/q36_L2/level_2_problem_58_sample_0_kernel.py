import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* x, float* out, float bias, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * D * H * W;
    if (idx >= total_elements) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int d = (idx / (H * W)) % D;
    int n = idx / (D * H * W);

    // Step 1: Numerically stable LogSumExp over channel dimension (dim=1)
    float max_val = -1e30f;
    for (int c = 0; c < C; c++) {
        int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        float val = x[input_idx];
        if (val > max_val) max_val = val;
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < C; c++) {
        int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        float val = x[input_idx];
        sum_exp += expf(val - max_val);
    }
    float lse = logf(sum_exp) + max_val;

    // Step 2: Activation (x * sigmoid(x + 3) / 6)
    float shifted = lse + 3.0f;
    float sigmoid_val = 1.0f / (1.0f + expf(-shifted));
    float activated = lse * sigmoid_val / 6.0f;

    // Step 3: Subtract bias
    float result = activated - bias;

    // Step 4: Clamp to [-1, 1]
    if (result < -1.0f) result = -1.0f;
    else if (result > 1.0f) result = 1.0f;

    out[idx] = result;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias_tensor) {
    auto N = x.size(0);
    auto C = x.size(1);
    auto D = x.size(2);
    auto H = x.size(3);
    auto W = x.size(4);

    auto out = torch::empty({N, 1, D, H, W}, x.options());
    float bias_val = bias_tensor.data_ptr<float>()[0];

    const int block_size = 256;
    int total_elements = N * D * H * W;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), bias_val, N, C, D, H, W);
    return out;
}
"""

fused_ops_cpp_source = "torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor bias_tensor);"

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=fused_ops_cpp_source,
    cuda_sources=fused_ops_source,
    functions=["fused_ops_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x.contiguous(), self.bias.contiguous())
        return x