import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* x, const float* w, float* y, 
                              int batch_size, int in_channels, int out_channels,
                              int height, int width, int kernel_height, int kernel_width,
                              int stride, int padding_h, int padding_w,
                              int dilation_h, int dilation_w,
                              int height_out, int width_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;
    
    if (idx < total_elements) {
        int w_out = idx % width_out;
        int h_out = (idx / width_out) % height_out;
        int c_out = (idx / (width_out * height_out)) % out_channels;
        int n = idx / (width_out * height_out * out_channels);
        
        float sum = 0.0f;
        
        for (int c_in = 0; c_in < in_channels; ++c_in) {
            for (int kh = 0; kh < kernel_height; ++kh) {
                for (int kw = 0; kw < kernel_width; ++kw) {
                    int h_in = h_out * stride - padding_h + kh * dilation_h;
                    int w_in = w_out * stride - padding_w + kw * dilation_w;
                    
                    if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                        int x_idx = ((n * in_channels + c_in) * height + h_in) * width + w_in;
                        int w_idx = ((c_out * in_channels + c_in) * kernel_height + kh) * kernel_width + kw;
                        sum += x[x_idx] * w[w_idx];
                    }
                }
            }
        }
        y[idx] = sum;
    }
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, int stride, int padding_h, int padding_w, int dilation_h, int dilation_w) {
    auto batch_size = x.size(0);
    auto in_channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);
    
    auto out_channels = w.size(0);
    auto kernel_height = w.size(2);
    auto kernel_width = w.size(3);
    
    int height_out = (height + 2 * padding_h - dilation_h * (kernel_height - 1) - 1) / stride + 1;
    int width_out = (width + 2 * padding_w - dilation_w * (kernel_width - 1) - 1) / stride + 1;
    
    auto y = torch::zeros({batch_size, out_channels, height_out, width_out}, x.options());
    
    const int block_size = 256;
    int total_elements = batch_size * out_channels * height_out * width_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(),
                                              batch_size, in_channels, out_channels,
                                              height, width, kernel_height, kernel_width,
                                              stride, padding_h, padding_w,
                                              dilation_h, dilation_w,
                                              height_out, width_out);
    
    return y;
}
"""

cpp_source = "torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, int stride, int padding_h, int padding_w, int dilation_h, int dilation_w);"

conv2d_module = load_inline(
    name="conv2d_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv2d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.stride = stride
        self.padding_h, self.padding_w = padding
        self.dilation_h, self.dilation_w = dilation
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_module.conv2d_cuda(x, self.conv2d.weight, self.stride, self.padding_h, self.padding_w, self.dilation_h, self.dilation_w)