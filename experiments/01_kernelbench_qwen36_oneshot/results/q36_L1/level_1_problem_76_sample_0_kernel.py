import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv1d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv1d_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch_size,
    int in_channels,
    int out_channels,
    int in_length,
    int kernel_size,
    int stride,
    int dilation,
    int padding,
    int length_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * length_out;

    if (idx >= total_elements) return;

    int l_out = idx % length_out;
    int c_out = (idx / length_out) % out_channels;
    int b = idx / (length_out * out_channels);

    float sum = 0.0f;

    for (int k = 0; k < kernel_size; ++k) {
        int l_in = l_out * stride + dilation * k - padding;
        if (l_in >= 0 && l_in < in_length) {
            for (int c_in = 0; c_in < in_channels; ++c_in) {
                sum += x[b * in_channels * in_length + c_in * in_length + l_in] *
                       weight[c_out * in_channels * kernel_size + c_in * kernel_size + k];
            }
        }
    }

    if (bias != nullptr) {
        sum += bias[c_out];
    }

    out[idx] = sum;
}

torch::Tensor conv1d_forward_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int dilation,
    int padding) {
    int batch_size = x.size(0);
    int in_channels = x.size(1);
    int in_length = x.size(2);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int length_out = (in_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    if (length_out < 0) length_out = 0;

    auto out = torch::empty({batch_size, out_channels, length_out}, x.options());

    const int block_size = 256;
    int total_elements = batch_size * out_channels * length_out;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_forward_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        batch_size, in_channels, out_channels, in_length,
        kernel_size, stride, dilation, padding, length_out
    );

    return out;
}
"""

conv1d_cpp_source = "torch::Tensor conv1d_forward_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride, int dilation, int padding);"

conv1d_module = load_inline(
    name="conv1d_custom",
    cpp_sources=conv1d_cpp_source,
    cuda_sources=conv1d_cuda_source,
    functions=["conv1d_forward_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=[""]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        if bias:
            self.bias_param = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias_param', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias_tensor = self.bias_param if self.bias_param is not None else torch.empty(0, device=x.device, dtype=x.dtype)
        return conv1d_module.conv1d_forward_cuda(x, self.weight, bias_tensor, self.stride, self.dilation, 0)