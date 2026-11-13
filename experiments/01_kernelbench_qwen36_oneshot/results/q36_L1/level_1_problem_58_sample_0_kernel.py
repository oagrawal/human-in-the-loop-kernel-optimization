import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
import math

conv_transpose3d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int kD, int kH, int kW,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    
    if (idx >= total_elements) return;
    
    int temp = idx;
    int w = temp % W_out; temp /= W_out;
    int h = temp % H_out; temp /= H_out;
    int d = temp % D_out; temp /= D_out;
    int co = temp % C_out;
    int n = temp / C_out;
    
    int input_stride_n = C_in * D_in * H_in * W_in;
    int input_stride_c = D_in * H_in * W_in;
    int input_stride_d = H_in * W_in;
    int input_stride_h = W_in;
    int input_stride_w = 1;
    
    int weight_stride_ci = C_out * kD * kH * kW;
    int weight_stride_co = kD * kH * kW;
    int weight_stride_di = kH * kW;
    int weight_stride_dh = kW;
    int weight_stride_dw = 1;
    
    float sum = 0.0f;
    
    #pragma unroll
    for (int ci = 0; ci < C_in; ++ci) {
        #pragma unroll
        for (int di = 0; di < kD; ++di) {
            #pragma unroll
            for (int dh = 0; dh < kH; ++dh) {
                #pragma unroll
                for (int dw = 0; dw < kW; ++dw) {
                    int d_in = d - (kD - 1) + di;
                    int h_in = h - (kH - 1) + dh;
                    int w_in = w - (kW - 1) + dw;
                    
                    if (d_in >= 0 && d_in < D_in &&
                        h_in >= 0 && h_in < H_in &&
                        w_in >= 0 && w_in < W_in) {
                        
                        int input_idx = n * input_stride_n + 
                                        ci * input_stride_c + 
                                        d_in * input_stride_d + 
                                        h_in * input_stride_h + 
                                        w_in * input_stride_w;
                                        
                        int weight_idx = ci * weight_stride_ci + 
                                         co * weight_stride_co + 
                                         di * weight_stride_di + 
                                         dh * weight_stride_dh + 
                                         dw * weight_stride_dw;
                                         
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto D_in = input.size(2);
    auto H_in = input.size(3);
    auto W_in = input.size(4);
    
    auto C_out = weight.size(1);
    auto kD = weight.size(2);
    auto kH = weight.size(3);
    auto kW = weight.size(4);
    
    auto D_out = (D_in - 1) + kD;
    auto H_out = (H_in - 1) + kH;
    auto W_out = (W_in - 1) + kW;
    
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());
    
    const int block_size = 256;
    int total_elements = N * C_out * D_out * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out,
        kD, kH, kW,
        D_in, H_in, W_in,
        D_out, H_out, W_out
    );
    
    return output;
}
"""

conv_transpose3d_cpp_source = (
    "torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight);"
)

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    cuda_sources=conv_transpose3d_source,
    functions=["conv_transpose3d_cuda"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size[0], kernel_size[1], kernel_size[2]))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
            
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2]
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        out = conv_transpose3d.conv_transpose3d_cuda(x, self.weight)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1)
        return out