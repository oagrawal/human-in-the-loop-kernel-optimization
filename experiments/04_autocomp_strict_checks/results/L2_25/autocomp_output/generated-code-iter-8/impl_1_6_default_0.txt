import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int N, int Cin, int Cout, int Hin, int Win,
    int KH, int KW, int PH, int PW) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Hout = Hin - KH + 1 + 2*PH;
    int Wout = Win - KW + 1 + 2*PW;
    int HWout = Hout * Wout;
    int total_elements = N * HWout;
    
    if (idx >= total_elements) return;
    
    int n = idx / HWout;
    int hw = idx % HWout;
    int h_out = hw / Wout;
    int w_out = hw % Wout;
    
    int h_in_start = h_out - PH;
    int w_in_start = w_out - PW;
    
    int base_x_offset = n * Cin * Hin * Win;
    int base_h_win = h_in_start * Win;
    int w_in = w_in_start;
    
    float min_val = 0.0f;
    bool first = true;
    
    int w_cout_stride = Cin * KH * KW;
    int x_cin_stride = Hin * Win;
    
    for (int c_out = 0; c_out < Cout; ++c_out) {
        float sum = 0.0f;
        if (b != nullptr) {
            sum = b[c_out];
        }
        
        for (int c_in = 0; c_in < Cin; ++c_in) {
            int w_cin_off = c_in * KH * KW;
            int x_cin_off = c_in * x_cin_stride;
            
            for (int kh = 0; kh < KH; ++kh) {
                int x_h_off = base_h_win + kh * Win;
                int w_kh_off = kh * KW;
                
                for (int kw = 0; kw < KW; ++kw) {
                    sum += x[base_x_offset + x_cin_off + x_h_off + w_in] * 
                           w[c_out * w_cout_stride + w_cin_off + w_kh_off + kw];
                }
            }
        }
        
        if (first) {
            min_val = sum;
            first = false;
        } else if (sum < min_val) {
            min_val = sum;
        }
    }
    
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    auto N = x.size(0);
    auto Cin = x.size(1);
    auto Hin = x.size(2);
    auto Win = x.size(3);
    
    auto Cout = w.size(0);
    auto KH = w.size(2);
    auto KW = w.size(3);
    
    int PH = 0;
    int PW = 0;
    
    int Hout = Hin - KH + 1 + 2*PH;
    int Wout = Win - KW + 1 + 2*PW;
    
    auto out = torch::empty({N, 1, Hout, Wout}, x.options());
    
    int threads = 256;
    int blocks = (N * Hout * Wout + threads - 1) / threads;
    
    fused_conv_min_tanh_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        N, Cin, Cout, Hin, Win, KH, KW, PH, PW
    );
    
    return out;
}
"""

cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_conv_min_tanh_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_conv_min_tanh_forward", &fused_conv_min_tanh_forward, "Fused Conv2d + Min + Double Tanh (CUDA)");
}
"""

_custom_ops = load_inline(
    name='fused_conv_min_tanh',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    extra_cuda_cflags=['-O3', '--expt-relaxed-constexpr', '--use_fast_math'],
    extra_cflags=['-O3'],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        w = self.conv.weight
        b = self.conv.bias
        x = _custom_ops.fused_conv_min_tanh_forward(x, w, b)
        return x

def get_inputs():
    return [torch.rand(128, 16, 256, 256).cuda()]

def get_init_inputs():
    return [16, 64, 3]
