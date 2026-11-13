import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv1d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv1d_kernel(const float* in, const float* weight, const float* bias, float* out,
                              int batch_size, int in_channels, int out_channels, int kernel_size,
                              int length, int stride, int padding, int dilation, int length_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_channels * length_out;
    if (idx >= total) return;

    int b = idx / (out_channels * length_out);
    int rem = idx % (out_channels * length_out);
    int c_out = rem / length_out;
    int i = rem % length_out;

    float acc = 0.0f;
    int i_start = i * stride - padding;

    for (int k = 0; k < kernel_size; ++k) {
        int i_in = i_start + k * dilation;
        if (i_in >= 0 && i_in < length) {
            int w_offset = c_out * in_channels * kernel_size + k;
            int in_offset = b * in_channels * length + i_in;
            for (int c_in = 0; c_in < in_channels; ++c_in) {
                acc += weight[w_offset + c_in * kernel_size] * in[in_offset + c_in * length];
            }
        }
    }

    if (bias != nullptr) {
        acc += bias[c_out];
    }
    out[idx] = acc;
}

torch::Tensor conv1d_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int dilation) {
    int batch_size = in.size(0);
    int in_channels = in.size(1);
    int length = in.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int length_out = (length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto out = torch::zeros({batch_size, out_channels, length_out}, in.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * length_out;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    auto in_ptr = in.data_ptr<float>();
    auto weight_ptr = weight.data_ptr<float>();
    auto out_ptr = out.data_ptr<float>();
    auto bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    conv1d_kernel<<<num_blocks, block_size>>>(in_ptr, weight_ptr, bias_ptr, out_ptr,
                                              batch_size, in_channels, out_channels, kernel_size,
                                              length, stride, padding, dilation, length_out);
    return out;
}
"""

conv1d_cpp_source = "torch::Tensor conv1d_cuda(torch::Tensor in, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);"

conv1d_module = load_inline(
    name="conv1d_cuda_module",
    cpp_sources=conv1d_cpp_source,
    cuda_sources=conv1d_cuda_source,
    functions=["conv1d_cuda"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_buffer('bias_param', torch.zeros(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias_tensor = self.bias_param.to(x.device) if self.bias_param.numel() > 0 else torch.empty(0, dtype=torch.float32, device=x.device)
        return conv1d_module.conv1d_cuda(x, self.weight.to(x.device), bias_tensor, self.stride, self.padding, self.dilation)