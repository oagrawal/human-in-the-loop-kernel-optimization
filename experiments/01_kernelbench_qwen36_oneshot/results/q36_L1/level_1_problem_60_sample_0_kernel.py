import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <cuda_runtime.h>

__global__ void conv3d_forward_kernel(const float* input, const float* weight, const float* bias,
                                      float* output,
                                      int batch, int in_channels, int height, int width, int depth,
                                      int out_channels, int ksize_h, int ksize_w, int ksize_d,
                                      int out_h, int out_w, int out_d,
                                      int stride_h, int stride_w, int stride_d, int pad_h, int pad_w, int pad_d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)batch * out_channels * out_h * out_w * out_d;
    if (idx >= total) return;

    int b = idx / (out_channels * out_h * out_w * out_d);
    int rest = idx % (out_channels * out_h * out_w * out_d);
    int co = rest / (out_h * out_w * out_d);
    rest %= (out_h * out_w * out_d);
    int oh = rest / (out_w * out_d);
    int ow = (rest % (out_w * out_d)) / out_d;
    int od = rest % out_d;

    float sum = 0.0f;
    for (int ci = 0; ci < in_channels; ++ci) {
        for (int kh = 0; kh < ksize_h; ++kh) {
            for (int kw = 0; kw < ksize_w; ++kw) {
                for (int kd = 0; kd < ksize_d; ++kd) {
                    int ih = oh * stride_h - pad_h + kh;
                    int iw = ow * stride_w - pad_w + kw;
                    int id = od * stride_d - pad_d + kd;
                    if (ih >= 0 && ih < height && iw >= 0 && iw < width && id >= 0 && id < depth) {
                        int input_idx = ((b * in_channels + ci) * depth + id) * width * height + iw * height + ih;
                        int weight_idx = ((co * in_channels + ci) * ksize_d + kd) * ksize_w + kw) * ksize_h + kh;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }
    if (bias != nullptr) sum += bias[co];
    output[idx] = sum;
}
"""

cpp_source = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

torch::Tensor conv3d_forward_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int stride_h, int stride_w, int stride_d,
                                  int pad_h, int pad_w, int pad_d) {
    int batch = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int depth = input.size(4);

    int out_channels = weight.size(0);
    int ksize_h = weight.size(1);
    int ksize_w = weight.size(2);
    int ksize_d = weight.size(3);

    int out_h = (height + 2 * pad_h - ksize_h) / stride_h + 1;
    int out_w = (width + 2 * pad_w - ksize_w) / stride_w + 1;
    int out_d = (depth + 2 * pad_d - ksize_d) / stride_d + 1;

    auto output = torch::zeros({batch, out_channels, out_h, out_w, out_d}, input.options());

    int block = 256;
    int grid = (batch * out_channels * out_h * out_w * out_d + block - 1) / block;

    float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    conv3d_forward_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias_ptr, output.data_ptr<float>(),
        batch, in_channels, height, width, depth,
        out_channels, ksize_h, ksize_w, ksize_d,
        out_h, out_w, out_d,
        stride_h, stride_w, stride_d, pad_h, pad_w, pad_d);

    return output;
}
"""

conv3d_cuda = load_inline(
    name="conv3d_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv3d_forward_cuda"],
    verbose=False,
    extra_cflags=[""],
    extra_ldflags=[""],
    extra_cuda_cflags=["-O3"]
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight
        b = self.conv.bias if self.conv.bias is not None else torch.empty(0, device=x.device, dtype=x.dtype)
        
        stride_h, stride_w, stride_d = self.conv.stride if isinstance(self.conv.stride, tuple) else (self.conv.stride,)*3
        pad_h, pad_w, pad_d = self.conv.padding if isinstance(self.conv.padding, tuple) else (self.conv.padding,)*3
        
        return conv3d_cuda.conv3d_forward_cuda(x, w, b, stride_h, stride_w, stride_d, pad_h, pad_w, pad_d)