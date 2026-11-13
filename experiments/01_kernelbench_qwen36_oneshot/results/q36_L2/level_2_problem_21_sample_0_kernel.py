import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_bias_scale_sigmoid_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* scale,
    float* output,
    int N, int C_in, int C_out,
    int H_in, int W_in, int H_out, int W_out,
    int K) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);

    float sum = 0.0f;
    int weight_offset = c_out * C_in * K * K;
    int input_offset_base = n * C_in * H_in * W_in;

    for (int c_in = 0; c_in < C_in; c_in++) {
        int input_c_offset = input_offset_base + c_in * H_in * W_in;
        int weight_c_offset = weight_offset + c_in * K * K;
        for (int kh = 0; kh < K; kh++) {
            int in_h = h + kh;
            int input_h_offset = input_c_offset + in_h * W_in;
            int weight_h_offset = weight_c_offset + kh * K;
            for (int kw = 0; kw < K; kw++) {
                sum += input[input_h_offset + w + kw] * weight[weight_h_offset + kw];
            }
        }
    }
    sum += bias[c_out];
    sum *= scale[c_out];
    sum = 1.0f / (1.0f + expf(-sum));
    
    output[idx] = sum;
}

torch::Tensor fused_conv_bias_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale) {
    
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto K = weight.size(2);
    auto H_out = H_in - K + 1;
    auto W_out = W_in - K + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    int total_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_bias_scale_sigmoid_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out,
        H_in, W_in, H_out, W_out,
        K
    );
    
    return output;
}
"""

fused_cpp = "torch::Tensor fused_conv_bias_scale_sigmoid_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale);"

fused_op = load_inline(
    name="fused_op",
    cpp_sources=fused_cpp,
    cuda_sources=fused_source,
    functions=["fused_conv_bias_scale_sigmoid_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = fused_op.fused_conv_bias_scale_sigmoid_cuda(
            x.contiguous(),
            self.conv.weight.contiguous(),
            self.bias.flatten().contiguous(),
            self.scale.flatten().contiguous()
        )
        x = self.group_norm(x)
        return x