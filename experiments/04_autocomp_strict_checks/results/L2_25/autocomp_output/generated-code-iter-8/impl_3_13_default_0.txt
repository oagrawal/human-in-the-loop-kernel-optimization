import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int N, int C_in, int C_out, int H, int W, int K) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;

    if (idx < total_elements) {
        int n = idx / (H * W);
        int rem = idx - n * (H * W);
        int h = rem / W;
        int w = rem - h * W;

        float min_val = 1e38f;

        // Loop over output channels
        #pragma unroll
        for (int c_out = 0; c_out < C_out; ++c_out) {
            float acc = bias ? bias[c_out] : 0.0f;

            // 3x3 Convolution
            #pragma unroll
            for (int kh = 0; kh < K; ++kh) {
                int h_in = h + kh - K / 2;
                if (h_in < 0 || h_in >= H) continue;
                
                #pragma unroll
                for (int kw = 0; kw < K; ++kw) {
                    int w_in = w + kw - K / 2;
                    if (w_in < 0 || w_in >= W) continue;

                    // Iterate over input channels
                    #pragma unroll
                    for (int c_in = 0; c_in < C_in; ++c_in) {
                        float xi = x[(n * C_in + c_in) * H * W + h_in * W + w_in];
                        float wi = weight[(c_out * C_in + c_in) * K * K + kh * K + kw];
                        acc += xi * wi;
                    }
                }
            }
            if (acc < min_val) min_val = acc;
        }
        
        out[idx] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    auto N = x.size(0);
    auto C_in = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);
    auto C_out = weight.size(0);
    auto K = weight.size(2);
    
    auto out = torch::empty({N, 1, H, W}, x.options());

    int threads = 256;
    int blocks = (N * H * W + threads - 1) / threads;

    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    fused_conv_min_tanh_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        out.data_ptr<float>(),
        N, C_in, C_out, H, W, K
    );
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh_forward", &fused_conv_min_tanh_forward, "Fused conv, min, tanh");
}
"""

_custom_ops = load_inline(
    name='fused_conv_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias
        # Fused operation
        x = _custom_ops.fused_conv_min_tanh_forward(x, weight, bias)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
