import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose3d
conv_transpose3d_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* __restrict__ x, 
    const float* __restrict__ w, 
    float* __restrict__ y, 
    const float* __restrict__ bias,
    int b, int cin, int cout, int k, int stride, int padding, int out_pad,
    int idim, int hdim, int wdim,
    int odim, int ohdim, int owdim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out = b * cout * odim * ohdim * owdim;
    if (idx >= total_out) return;
    
    int temp = idx;
    int w_out = temp % owdim;
    temp /= owdim;
    int h_out = temp % ohdim;
    temp /= ohdim;
    int d_out = temp % odim;
    temp /= odim;
    int c_out = temp % cout;
    int b_idx = temp;
    
    float sum = 0.0f;
    
    int x_b_offset = b_idx * cin * idim * hdim * wdim;
    int w_c_out_offset = c_out * cin * k * k * k;
    
    for (int c_in = 0; c_in < cin; ++c_in) {
        int x_c_offset = c_in * idim * hdim * wdim;
        int w_c_in_offset = w_c_out_offset + c_in * k * k * k;
        
        for (int k_d = 0; k_d < k; ++k_d) {
            int d_in = d_out * stride - 2 * padding + k_d + out_pad;
            if (d_in < 0 || d_in >= idim) continue;
            int x_d_offset = d_in * hdim * wdim;
            
            for (int k_h = 0; k_h < k; ++k_h) {
                int h_in = h_out * stride - 2 * padding + k_h + out_pad;
                if (h_in < 0 || h_in >= hdim) continue;
                int x_h_offset = h_in * wdim;
                
                for (int k_w = 0; k_w < k; ++k_w) {
                    int w_in = w_out * stride - 2 * padding + k_w + out_pad;
                    if (w_in < 0 || w_in >= wdim) continue;
                    
                    float x_val = x[x_b_offset + x_c_offset + x_d_offset + x_h_offset + w_in];
                    float w_val = w[w_c_in_offset + k_d * k * k + k_h * k + k_w];
                    sum += x_val * w_val;
                }
            }
        }
    }
    
    if (bias) {
        sum += bias[c_out];
    }
    
    y[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias, 
                                    int stride, int padding, int output_padding) {
    auto b = x.size(0);
    auto cin = x.size(1);
    auto idim = x.size(2);
    auto hdim = x.size(3);
    auto wdim = x.size(4);
    
    auto cout = w.size(0);
    auto k = w.size(2);
    
    auto odim = (idim - 1) * stride - 2 * padding + k + output_padding;
    auto ohdim = (hdim - 1) * stride - 2 * padding + k + output_padding;
    auto owdim = (wdim - 1) * stride - 2 * padding + k + output_padding;
    
    auto y = torch::zeros({b, cout, odim, ohdim, owdim}, x.options());
    
    const int block_size = 256;
    int total_out = b * cout * odim * ohdim * owdim;
    const int num_blocks = (total_out + block_size - 1) / block_size;
    
    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), 
        w.data_ptr<float>(), 
        y.data_ptr<float>(), 
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        b, cin, cout, k, stride, padding, output_padding,
        idim, hdim, wdim,
        odim, ohdim, owdim
    );
    
    return y;
}
"""

conv_transpose3d_cpp_source = (
    "torch::Tensor conv_transpose3d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias, "
    "int stride, int padding, int output_padding);"
)

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    cuda_sources=conv_transpose3d_source,
    functions=["conv_transpose3d_cuda"],
    verbose=True,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.custom_op = conv_transpose3d
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias
        # Ensure bias is a valid tensor for the custom op
        bias_tensor = bias if bias is not None else torch.empty(0, device=x.device)
        return self.custom_op.conv_transpose3d_cuda(x, w, bias_tensor, 
                                                    self.conv_transpose3d.stride[0], 
                                                    self.conv_transpose3d.padding[0], 
                                                    self.conv_transpose3d.output_padding[0])

def get_inputs():
    batch_size = 8
    in_channels = 48
    out_channels = 48
    kernel_size = 3
    depth = 64
    height = 64
    width = 64
    x = torch.rand(batch_size, in_channels, depth, height, width).cuda()
    return [x]

def get_init_inputs():
    return [48, 48, 3]