import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <limits>

__global__ void fused_conv_scale_min_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int H_out, int W_out,
    float scale_factor)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h = hw / W_out;
    int w = hw % W_out;

    float min_val = std::numeric_limits<float>::max();

    for (int c_out = 0; c_out < C_out; ++c_out) {
        float sum = 0.0f;
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int ky = 0; ky < K; ++ky) {
                for (int kx = 0; kx < K; ++kx) {
                    int h_in = h + ky;
                    int w_in = w + kx;
                    sum += input[((n * C_in + c_in) * H_in + h_in) * W_in + w_in] *
                           weight[(c_out * C_in + c_in) * K * K + ky * K + kx];
                }
            }
        }
        sum += bias[c_out];
        sum *= scale_factor;
        if (sum < min_val) {
            min_val = sum;
        }
    }
    output[idx] = min_val;
}

torch::Tensor fused_conv_scale_min_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale_factor) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);
    auto K = weight.size(2);

    auto H_out = H_in - K + 1;
    auto W_out = W_in - K + 1;

    auto output = torch::zeros({N, H_out * W_out}, input.options());

    const int block_size = 256;
    int total_elements = N * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_scale_min_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, H_out, W_out,
        scale_factor
    );

    return output.reshape({N, 1, H_out, W_out});
}
"""

fused_cpp_source = "torch::Tensor fused_conv_scale_min_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scale_factor);"

fused_module = load_inline(
    name="fused_conv_scale_min",
    cpp_sources=fused_cpp_source,
    cuda_sources=fused_source,
    functions=["fused_conv_scale_min_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)
        self.scale_factor = scale_factor
        self.fused_op = fused_module.fused_conv_scale_min_cuda

    def forward(self, x):
        x = self.fused_op(x.contiguous(), self.conv.weight.contiguous(), self.conv.bias.contiguous(), self.scale_factor)
        return x