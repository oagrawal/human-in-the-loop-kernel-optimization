import torch
import torch.nn as nn
import torch.utils.cpp_extension

# CUDA kernel source for fused transposed conv, addition, and HardSwish activation
cuda_sources = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// HardSwish: hardswish(x) = x * max(0, min(6, x + 3)) / 6
__device__ __forceinline__ float hardswish(float x) {
    return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

__global__ void fused_transposed_conv_add_hardswish_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ add_input,
    float* __restrict__ out,
    int N, int C_in, int C_out,
    int iD, int iH, int iW,
    int oD, int oH, int oW,
    int kD, int kH, int kW,
    int stride, int padding, int output_padding) {

    int total_out = N * C_out * oD * oH * oW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;

    // Decode linear index to (n, c_out, oD, oH, oW)
    int tmp = idx;
    int oW_idx = tmp % oW; tmp /= oW;
    int oH_idx = tmp % oH; tmp /= oH;
    int oD_idx = tmp % oD; tmp /= oD;
    int c_out = tmp % C_out; tmp /= C_out;
    int n = tmp;

    float acc = 0.0f;

    // Iterate over kernel spatial dimensions and input channels
    for (int kd = 0; kd < kD; ++kd) {
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                // Compute corresponding input spatial indices using the inverse mapping
                // derived from PyTorch's ConvTranspose3d forward formula:
                // out = stride * (in - 1) - 2*padding + k + output_padding
                int in_d = (oD_idx + 2 * padding - kd - output_padding + 1) / stride;
                int in_h = (oH_idx + 2 * padding - kh - output_padding + 1) / stride;
                int in_w = (oW_idx + 2 * padding - kw - output_padding + 1) / stride;

                if (in_d < 0 || in_d >= iD || in_h < 0 || in_h >= iH || in_w < 0 || in_w >= iW) {
                    continue;
                }

                // Accumulate contributions from all input channels
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    int x_idx = (((n * C_in + c_in) * iD + in_d) * iH + in_h) * iW + in_w;
                    int w_idx = (((c_out * C_in + c_in) * kD + kd) * kH + kh) * kW + kw;
                    acc += x[x_idx] * weight[w_idx];
                }
            }
        }
    }

    // Add convolution bias
    acc += bias[c_out];

    // Add external input tensor
    int ai_idx = ((n * C_out + c_out) * oD + oD_idx) * oH + oH_idx) * oW + oW_idx;
    acc += add_input[ai_idx];

    // Apply activation: acc * hardswish(acc)
    acc = acc * hardswish(acc);

    // Write final result to output tensor
    out[ai_idx] = acc;
}

torch::Tensor fused_transposed_conv_add_hardswish(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add_input,
    int stride, int padding, int output_padding) {

    auto options = x.options();
    int N = x.size(0);
    int C_in = x.size(1);
    int iD = x.size(2);
    int iH = x.size(3);
    int iW = x.size(4);

    int C_out = weight.size(0);
    int kD = weight.size(2);
    int kH = weight.size(3);
    int kW = weight.size(4);

    int oD = add_input.size(2);
    int oH = add_input.size(3);
    int oW = add_input.size(4);

    auto out = torch::zeros({N, C_out, oD, oH, oW}, options);

    int threads = 256;
    int blocks = (N * C_out * oD * oH * oW + threads - 1) / threads;

    fused_transposed_conv_add_hardswish_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C_in, C_out,
        iD, iH, iW,
        oD, oH, oW,
        kD, kH, kW,
        stride, padding, output_padding
    );

    return out;
}
"""

cpp_sources = r"""
torch::Tensor fused_transposed_conv_add_hardswish(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor add_input,
    int stride, int padding, int output_padding);
"""

# Compile and load the inline CUDA extension
ext = torch.utils.cpp_extension.load_inline(
    name='fused_conv_ops',
    cpp_sources=cpp_sources,
    cuda_sources=cuda_sources,
    functions=['fused_transposed_conv_add_hardswish'],
    verbose=False,
    extra_cuda_cflags=['-O3']
)


class ModelNew(nn.Module):
    """
    Optimized ModelNew that fuses 3D transposed convolution, element-wise addition,
    and HardSwish activation into a single custom CUDA kernel to minimize 
    global memory traffic and kernel launch overhead.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        # Store hyperparameters for direct kernel launch
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x, add_input):
        # Extract parameters from the standard module
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        
        # Launch fused kernel
        out = ext.fused_transposed_conv_add_hardswish(
            x, weight, bias, add_input,
            self.stride, self.padding, self.output_padding
        )
        return out
