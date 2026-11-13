import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

# CUDA Source Code
cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    int n, int c_in, int c_out,
    int iD, int iH, int iW,
    int oD, int oH, int oW,
    int kD, int kH, int kW,
    int stride, int padding, int dilation, int groups,
    int x_stride_n, int x_stride_c, int x_stride_d, int x_stride_h, int x_stride_w,
    int w_stride_c_in, int w_stride_c_out, int w_stride_kd, int w_stride_kh, int w_stride_kw
) {
    // 1D grid mapping to output elements
    // Order: n, c_out, d, h, w
    int total_elements = n * c_out * oD * oH * oW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= total_elements) return;
    
    // Decode 1D index to 5D coordinates
    int temp = idx;
    int w = temp % oW;
    temp /= oW;
    int h = temp % oH;
    temp /= oH;
    int d = temp % oD;
    temp /= oD;
    int c = temp % c_out;
    int n_idx = temp;
    
    float sum = 0.0f;
    
    // Groups handling
    int c_in_group_size = c_in / groups;
    int c_out_group_size = c_out / groups;
    int c_group = c / c_out_group_size;
    int c_in_group_offset = c_group * c_in_group_size;
    int c_out_part = c % c_out_group_size;
    
    // Precompute weight offset for c_out_part
    int w_c_out_offset = c_out_part * w_stride_c_out;
    
    for (int c_in_idx = 0; c_in_idx < c_in_group_size; ++c_in_idx) {
        int real_c_in = c_in_group_offset + c_in_idx;
        
        // Weight access: weight[real_c_in][c_out_part][...][...][...]
        float w_base = weight[real_c_in * w_stride_c_in + w_c_out_offset];
        
        for (int kd = 0; kd < kD; ++kd) {
            int in_d = d * stride - padding + kd * dilation;
            if (in_d < 0 || in_d >= iD) continue;
            
            float w_kd = w_base + kd * w_stride_kd;
            
            for (int kh = 0; kh < kH; ++kh) {
                int in_h = h * stride - padding + kh * dilation;
                if (in_h < 0 || in_h >= iH) continue;
                
                float w_kh = w_kd + kh * w_stride_kh;
                
                for (int kw = 0; kw < kW; ++kw) {
                    int in_w = w * stride - padding + kw * dilation;
                    if (in_w < 0 || in_w >= iW) continue;
                    
                    // x access: x[n_idx][real_c_in][in_d][in_h][in_w]
                    float x_val = x[n_idx * x_stride_n + real_c_in * x_stride_c + in_d * x_stride_d + in_h * x_stride_h + in_w * x_stride_w];
                    
                    sum += x_val * (w_kh + kw * w_stride_kw);
                }
            }
        }
    }
    
    if (bias != nullptr) {
        sum += bias[c];
    }
    
    y[idx] = sum;
}
"""

cpp_source = r"""
#include <torch/extension.h>
#include <vector>
#include <string>

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    if (!x.is_cuda()) throw std::runtime_error("x must be CUDA tensor");
    if (!weight.is_cuda()) throw std::runtime_error("weight must be CUDA tensor");
    if (!bias.is_cuda()) throw std::runtime_error("bias must be CUDA tensor");

    int n = x.size(0);
    int c_in = x.size(1);
    int iD = x.size(2);
    int iH = x.size(3);
    int iW = x.size(4);

    // Weight shape for ConvTranspose3d: (in_channels, out_channels/groups, kD, kH, kW)
    int c_out = weight.size(1) * groups;
    int kD = weight.size(2);
    int kH = weight.size(3);
    int kW = weight.size(4);

    int oD = (iD - 1) * stride - 2 * padding + dilation * (kD - 1) + output_padding + 1;
    int oH = (iH - 1) * stride - 2 * padding + dilation * (kH - 1) + output_padding + 1;
    int oW = (iW - 1) * stride - 2 * padding + dilation * (kW - 1) + output_padding + 1;

    auto y = torch::empty({n, c_out, oD, oH, oW}, x.options());

    auto x_strides = x.strides();
    auto w_strides = weight.strides();
    
    int x_stride_n = x_strides[0];
    int x_stride_c = x_strides[1];
    int x_stride_d = x_strides[2];
    int x_stride_h = x_strides[3];
    int x_stride_w = x_strides[4];

    int w_stride_c_in = w_strides[0];
    int w_stride_c_out = w_strides[1];
    int w_stride_kd = w_strides[2];
    int w_stride_kh = w_strides[3];
    int w_stride_kw = w_strides[4];

    int total_elements = n * c_out * oD * oH * oW;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    const float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        y.data_ptr<float>(),
        n, c_in, c_out,
        iD, iH, iW,
        oD, oH, oW,
        kD, kH, kW,
        stride, padding, dilation, groups,
        x_stride_n, x_stride_c, x_stride_d, x_stride_h, x_stride_w,
        w_stride_c_in, w_stride_c_out, w_stride_kd, w_stride_kh, w_stride_kw
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }

    return y;
}
"""

# Compile the inline CUDA code
conv_transpose3d_lib = load_inline(
    name="conv_transpose3d_lib",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_transpose3d_cuda"],
    verbose=False,
    extra_cflags=["-O2"],
    extra_cuda_cflags=["-O2"]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias_flag = bias
        
        # Weight shape for ConvTranspose3d: (in_channels, out_channels/groups, kD, kH, kW)
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels // groups, kernel_size, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias_tensor = self.bias
        if bias_tensor is None:
            bias_tensor = torch.empty(0, dtype=torch.float32, device=x.device)
            
        return conv_transpose3d_lib.conv_transpose3d_cuda(
            x, self.weight, bias_tensor, self.stride, self.padding, self.output_padding, self.dilation, self.groups
        )