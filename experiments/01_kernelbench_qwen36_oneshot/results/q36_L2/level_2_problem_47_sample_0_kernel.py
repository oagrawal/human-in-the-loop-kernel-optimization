import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv3d_mish_tanh_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ inline float mish_tanh(float x) {
    float exp_x = expf(x);
    float tanh_ln = tanhf(logf(1.0f + exp_x));
    float mish = x * tanh_ln;
    return tanhf(mish);
}

__global__ void conv3d_mish_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    const int N, const int Cin, const int Cout,
    const int D, const int H, const int W,
    const int kD, const int kH, const int kW,
    const int sD, const int sH, const int sW,
    const int pD, const int pH, const int pW,
    const int oD, const int oH, const int oW) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * Cout * oD * oH * oW;
    if (idx >= total) return;

    int w_idx = idx % oW; int t1 = idx / oW;
    int h_idx = t1 % oH; int t2 = t1 / oH;
    int d_idx = t2 % oD; int t3 = t2 / oD;
    int c_out = t3 % Cout; int n = t3 / Cout;

    float sum = 0.0f;
    for (int c_in = 0; c_in < Cin; ++c_in) {
        for (int kd = 0; kd < kD; ++kd) {
            int d_in = d_idx * sD - pD + kd;
            if (d_in < 0 || d_in >= D) continue;
            for (int kh = 0; kh < kH; ++kh) {
                int h_in = h_idx * sH - pH + kh;
                if (h_in < 0 || h_in >= H) continue;
                for (int kw = 0; kw < kW; ++kw) {
                    int w_in = w_idx * sW - pW + kw;
                    if (w_in < 0 || w_in >= W) continue;
                    
                    float x_val = x[n * Cin * D * H * W + c_in * D * H * W + d_in * H * W + h_in * W + w_in];
                    float w_val = w[c_out * Cin * kD * kH * kW + c_in * kD * kH * kW + kd * kH * kW + kh * kW + kw];
                    sum += x_val * w_val;
                }
            }
        }
    }
    sum += b[c_out];
    out[idx] = mish_tanh(sum);
}

torch::Tensor conv3d_mish_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, int sD, int sH, int sW, int pD, int pH, int pW) {
    int N = x.size(0);
    int Cin = x.size(1);
    int D = x.size(2);
    int H = x.size(3);
    int W = x.size(4);
    
    int Cout = w.size(0);
    int kD = w.size(2);
    int kH = w.size(3);
    int kW = w.size(4);
    
    int oD = (D + 2 * pD - kD) / sD + 1;
    int oH = (H + 2 * pH - kH) / sH + 1;
    int oW = (W + 2 * pW - kW) / sW + 1;
    
    auto out = torch::empty({N, Cout, oD, oH, oW}, x.options());
    
    const int block_size = 256;
    int total_threads = N * Cout * oD * oH * oW;
    int num_blocks = (total_threads + block_size - 1) / block_size;
    
    conv3d_mish_tanh_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(),
        N, Cin, Cout, D, H, W, kD, kH, kW, sD, sH, sW, pD, pH, pW, oD, oH, oW
    );
    
    return out;
}
"""

conv3d_mish_tanh_cpp_source = "torch::Tensor conv3d_mish_tanh_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, int sD, int sH, int sW, int pD, int pH, int pW);"

conv3d_mish_tanh = load_inline(
    name="conv3d_mish_tanh",
    cpp_sources=conv3d_mish_tanh_cpp_source,
    cuda_sources=conv3d_mish_tanh_cuda_source,
    functions=["conv3d_mish_tanh_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        
    def forward(self, x):
        w = self.conv.weight.to(x.device)
        b = self.conv.bias.to(x.device)
        
        return conv3d_mish_tanh.conv3d_mish_tanh_cuda(
            x, w, b,
            self.conv.stride[0], self.conv.stride[1], self.conv.stride[2],
            self.conv.padding[0], self.conv.padding[1], self.conv.padding[2]
        )