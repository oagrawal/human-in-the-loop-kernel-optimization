import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv_transpose2d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int in_channels, int out_channels,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dil_h, int dil_w,
    int groups,
    int in_height, int in_width,
    int out_height, int out_width,
    int64_t in_stride_n, int64_t in_stride_c, int64_t in_stride_h, int64_t in_stride_w,
    int64_t w_stride_c, int64_t w_stride_h, int64_t w_stride_w,
    int64_t out_stride_n, int64_t out_stride_c, int64_t out_stride_h, int64_t out_stride_w)
{
    int nc = blockIdx.z;
    int n = nc / out_channels;
    int c = nc % out_channels;

    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int w = blockIdx.x * blockDim.x + threadIdx.x;

    if (h >= out_height || w >= out_width) return;

    int group = c / (out_channels / groups);
    int c_in_base = group * (in_channels / groups);
    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h * stride_h - pad_h + kh * dil_h;
            int w_in = w * stride_w - pad_w + kw * dil_w;
            if (h_in >= 0 && h_in < in_height && w_in >= 0 && w_in < in_width) {
                for (int ci = 0; ci < in_channels / groups; ++ci) {
                    int c_in = c_in_base + ci;
                    int64_t w_idx = c_in * (out_channels / groups * kernel_h * kernel_w) +
                                    (c - group * (out_channels / groups)) * (kernel_h * kernel_w) +
                                    kh * kernel_w + kw;
                    float w_val = weight[w_idx];
                    int64_t i_idx = n * in_stride_n + c_in * in_stride_c + h_in * in_stride_h + w_in * in_stride_w;
                    sum += w_val * input[i_idx];
                }
            }
        }
    }
    int64_t o_idx = n * out_stride_n + c * out_stride_c + h * out_stride_h + w * out_stride_w;
    output[o_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight,
                                    std::vector<int64_t> stride, std::vector<int64_t> padding,
                                    std::vector<int64_t> dilation, int64_t groups) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    int out_channels = weight.size(1) * groups;
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int stride_h = stride[0];
    int stride_w = stride[1];
    int pad_h = padding[0];
    int pad_w = padding[1];
    int dil_h = dilation[0];
    int dil_w = dilation[1];

    int out_height = (in_height - 1) * stride_h - 2 * pad_h + dil_h * (kernel_h - 1) + 1;
    int out_width = (in_width - 1) * stride_w - 2 * pad_w + dil_w * (kernel_w - 1) + 1;

    auto output = torch::zeros({batch_size, out_channels, out_height, out_width}, input.options());

    const int block_size_h = 8;
    const int block_size_w = 8;

    int64_t in_stride_n = in_channels * in_height * in_width;
    int64_t in_stride_c = in_height * in_width;
    int64_t in_stride_h = in_width;
    int64_t in_stride_w = 1;

    int64_t w_stride_c = kernel_h * kernel_w;
    int64_t w_stride_h = kernel_w;
    int64_t w_stride_w = 1;

    int64_t out_stride_n = out_channels * out_height * out_width;
    int64_t out_stride_c = out_height * out_width;
    int64_t out_stride_h = out_width;
    int64_t out_stride_w = 1;

    dim3 block(block_size_w, block_size_h, 1);
    dim3 grid((out_width + block_size_w - 1) / block_size_w,
              (out_height + block_size_h - 1) / block_size_h,
              out_channels * batch_size);

    conv_transpose2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dil_h, dil_w,
        groups,
        in_height, in_width,
        out_height, out_width,
        in_stride_n, in_stride_c, in_stride_h, in_stride_w,
        w_stride_c, w_stride_h, w_stride_w,
        out_stride_n, out_stride_c, out_stride_h, out_stride_w);

    return output;
}
"""

conv_transpose2d_cpp_source = "torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);"

conv_transpose2d = load_inline(
    name="conv_transpose2d",
    cpp_sources=conv_transpose2d_cpp_source,
    cuda_sources=conv_transpose2d_cuda_source,
    functions=["conv_transpose2d_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels // groups, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = conv_transpose2d.conv_transpose2d_cuda(
            x, self.weight,
            list(self.stride), list(self.padding), list(self.dilation), self.groups
        )
        if self.bias_param is not None:
            out = out + self.bias_param.view(1, -1, 1, 1)
        return out