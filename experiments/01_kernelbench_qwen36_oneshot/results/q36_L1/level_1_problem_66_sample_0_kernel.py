import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for im2col
im2col_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void im2col_kernel(const float* input, float* output, 
                              int N, int C, int D, int H, int W,
                              int K_d, int K_h, int K_w,
                              int stride_d, int stride_h, int stride_w,
                              int pad_d, int pad_h, int pad_w,
                              int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * K_d * K_h * K_w * D_out * H_out * W_out;
    
    if (idx < total_elements) {
        int temp = idx;
        
        // Calculate l = d_out * H_out * W_out + h_out * W_out + w_out
        int w_out = temp % W_out;
        temp /= W_out;
        int h_out = temp % H_out;
        temp /= H_out;
        int d_out = temp % D_out;
        temp /= D_out;
        
        // Calculate c_k = c * K_d * K_h * K_w + kd * K_h * K_w + kh * K_w + kw
        int kw = temp % K_w;
        temp /= K_w;
        int kh = temp % K_h;
        temp /= K_h;
        int kd = temp % K_d;
        temp /= K_d;
        int c = temp;
        
        // Calculate n
        int n = temp;
        
        // Calculate input coordinates
        int d_in = d_out * stride_d - pad_d + kd;
        int h_in = h_out * stride_h - pad_h + kh;
        int w_in = w_out * stride_w - pad_h + kw;
        
        // Check bounds and write
        if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
            int input_idx = ((n * C + c) * D + d_in) * H + h_in) * W + w_in;
            int output_idx = ((n * C * K_d * K_h * K_w + c * K_d * K_h * K_w + kd * K_h * K_w + kh * K_w + kw) * D_out + d_out) * H_out + h_out) * W_out + w_out;
            output[output_idx] = input[input_idx];
        } else {
            int output_idx = ((n * C * K_d * K_h * K_w + c * K_d * K_h * K_w + kd * K_h * K_w + kh * K_w + kw) * D_out + d_out) * H_out + h_out) * W_out + w_out;
            output[output_idx] = 0.0f;
        }
    }
}

torch::Tensor im2col_cuda(torch::Tensor input, int kernel_size_d, int kernel_size_h, int kernel_size_w,
                          int stride_d, int stride_h, int stride_w, int pad_d, int pad_h, int pad_w) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);
    
    auto D_out = (D + 2 * pad_d - kernel_size_d) / stride_d + 1;
    auto H_out = (H + 2 * pad_h - kernel_size_h) / stride_h + 1;
    auto W_out = (W + 2 * pad_w - kernel_size_w) / stride_w + 1;
    
    auto output = torch::zeros({N, C * kernel_size_d * kernel_size_h * kernel_size_w, D_out * H_out * W_out}, input.options());
    
    const int block_size = 256;
    int total_elements = N * C * kernel_size_d * kernel_size_h * kernel_size_w * D_out * H_out * W_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    im2col_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(),
                                              N, C, D, H, W,
                                              kernel_size_d, kernel_size_h, kernel_size_w,
                                              stride_d, stride_h, stride_w,
                                              pad_d, pad_h, pad_w,
                                              D_out, H_out, W_out);
    
    return output;
}
"""

im2col_cpp_source = (
    "torch::Tensor im2col_cuda(torch::Tensor input, int kernel_size_d, int kernel_size_h, int kernel_size_w,"
    "                          int stride_d, int stride_h, int stride_w, int pad_d, int pad_h, int pad_w);"
)

# Compile the inline CUDA code for im2col
im2col = load_inline(
    name="im2col",
    cpp_sources=im2col_cpp_source,
    cuda_sources=im2col_source,
    functions=["im2col_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, D, H, W = x.size()
        K_d, K_h, K_w = self.kernel_size
        stride_d, stride_h, stride_w = self.stride
        pad_d, pad_h, pad_w = self.padding
        
        # Perform im2col using custom CUDA operator
        im2col_out = im2col.im2col_cuda(x, K_d, K_h, K_w, stride_d, stride_h, stride_w, pad_d, pad_h, pad_w)
        
        # Reshape im2col output to (C * K_d * K_h * K_w, N * D_out * H_out * W_out)
        im2col_out = im2col_out.permute(0, 2, 1).reshape(C * K_d * K_h * K_w, N * (im2col_out.size(2)))
        
        # Get weight and bias
        weight = self.conv3d.weight  # (C_out, C * K_d * K_h * K_w)
        bias = self.conv3d.bias if self.bias else None
        
        # Perform matrix multiplication: (C_out, C * K) * (C * K, N * L) -> (C_out, N * L)
        out = torch.mm(weight, im2col_out)
        
        # Add bias if present
        if bias is not None:
            out = out + bias.view(self.out_channels, 1)
        
        # Reshape output to (N, C_out, D_out, H_out, W_out)
        out = out.view(N, self.out_channels, -1)
        D_out = (D + 2 * pad_d - K_d) // stride_d + 1
        H_out = (H + 2 * pad_h - K_h) // stride_h + 1
        W_out = (W + 2 * pad_w - K_w) // stride_w + 1
        out = out.view(N, self.out_channels, D_out, H_out, W_out)
        
        return out