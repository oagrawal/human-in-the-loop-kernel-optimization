import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the custom CUDA kernel for 3D Transposed Convolution
cuda_source = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int K_D, int K_H, int K_W,
    int S_D, int S_H, int S_W,
    int P_D, int P_H, int P_W,
    int OP_D, int OP_H, int OP_W,
    int groups) 
{
    int total_elements = N * C_out * D_out * H_out * W_out;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Decode linear index to (n, c, d, h, w)
    int temp = idx;
    int w = temp % W_out;
    temp /= W_out;
    int h = temp % H_out;
    temp /= H_out;
    int d = temp % D_out;
    temp /= D_out;
    int c = temp % C_out;
    int n = temp / C_out;

    float sum = 0.0f;
    int c_in_group_start = c * (C_in / groups);
    int c_in_group_end = (c + 1) * (C_in / groups);
    
    // Precompute strides for weight: (C_out, C_in/G, K_D, K_H, K_W)
    int w_stride_c = (C_in / groups) * K_D * K_H * K_W;
    int w_stride_kd = K_H * K_W;
    int w_stride_kh = K_W;
    
    // Precompute strides for input: (N, C_in, D_in, H_in, W_in)
    int x_stride_c = D_in * H_in * W_in;
    int x_stride_d = H_in * W_in;
    int x_stride_h = W_in;
    
    int w_kd_kh_kw = K_D * K_H * K_W;

    for (int k_d = 0; k_d < K_D; ++k_d) {
        for (int k_h = 0; k_h < K_H; ++k_h) {
            for (int k_w = 0; k_w < K_W; ++k_w) {
                // Calculate corresponding input coordinates
                int d_in = d * S_D - P_D + k_d;
                int h_in = h * S_H - P_H + k_h;
                int w_in = w * S_W - P_W + k_w;
                
                // Check bounds
                if (d_in >= 0 && d_in < D_in && 
                    h_in >= 0 && h_in < H_in && 
                    w_in >= 0 && w_in < W_in) {
                    
                    // Base input offset for the current group and spatial location
                    int input_offset = n * C_in * D_in * H_in * W_in + c_in_group_start * x_stride_c + d_in * x_stride_d + h_in * x_stride_h + w_in;
                    int weight_offset_base = c * w_stride_c;
                    
                    // Loop over input channels in the current group
                    for (int c_in = c_in_group_start; c_in < c_in_group_end; ++c_in) {
                        // Calculate weight index
                        int w_idx = weight_offset_base + (c_in - c_in_group_start) * w_kd_kh_kw + k_d * w_stride_kd + k_h * w_stride_kh + k_w;
                        
                        // Accumulate product
                        sum += input[input_offset + (c_in - c_in_group_start) * x_stride_c] * weight[w_idx];
                    }
                }
            }
        }
    }
    
    // Add bias if present
    if (bias != nullptr) {
        sum += bias[c];
    }
    
    // Write to output
    int out_idx = ((n * C_out + c) * D_out + d) * H_out + h) * W_out + w;
    output[out_idx] = sum;
}
"""

# C++ source code for the wrapper function
cpp_source = r"""
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups);
"""

# Compile the inline CUDA code
conv_transpose3d_module = load_inline(
    name='conv_transpose3d_module',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    """
    Optimized Model using custom CUDA operator for 3D Transposed Convolution.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        # Initialize weights
        # Shape: (out_channels, in_channels/groups, kernel_size[0], kernel_size[1], kernel_size[2])
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size[0], kernel_size[1], kernel_size[2]))
        
        if bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        else:
            self.register_buffer('bias_param', torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Prepare bias tensor for CUDA
        bias_tensor = self.bias_param if self.bias else torch.empty(0)
        
        # Call custom CUDA operator
        # Note: load_inline returns a module object, so we access the function via the module
        return conv_transpose3d_module.conv_transpose3d_cuda(
            x,
            self.weight,
            bias_tensor,
            list(self.stride),
            list(self.padding),
            list(self.output_padding),
            self.groups
        )