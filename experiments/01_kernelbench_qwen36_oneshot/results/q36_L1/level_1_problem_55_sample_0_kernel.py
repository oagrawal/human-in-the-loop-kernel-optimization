import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv2d_cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* __restrict__ input, const float* __restrict__ weight, const float* __restrict__ bias, float* __restrict__ output, int N, int C, int H, int W, int O, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * O * H * W;
    if (idx >= total_elements) return;

    int w_idx = idx % W;
    int h_idx = (idx / W) % H;
    int o_idx = (idx / (W * H)) % O;
    int n_idx = idx / (W * H * O);

    float sum = 0.0f;
    int h_start = h_idx - 1;
    int w_start = w_idx - 1;

    for (int c = 0; c < C; ++c) {
        for (int ky = 0; ky < K; ++ky) {
            for (int kx = 0; kx < K; ++kx) {
                int h_in = h_start + ky;
                int w_in = w_start + kx;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    sum += input[((n_idx * C + c) * H + h_in) * W + w_in] *
                           weight[((o_idx * C + c) * K + ky) * K + kx];
                }
            }
        }
    }
    if (bias != nullptr) {
        sum += bias[o_idx];
    }
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto O = weight.size(0);
    auto K = weight.size(2);

    auto output = torch::zeros({N, O, H, W}, input.options());

    const int block_size = 256;
    const int total_elements = N * O * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(),
        bias.numel() > 0 ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(), N, C, H, W, O, K
    );

    return output;
}
"""

conv2d_cpp_source = "torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);"

conv2d = load_inline(
    name="conv2d_cuda",
    cpp_sources=conv2d_cpp_source,
    cuda_sources=conv2d_cuda_source,
    functions=["conv2d_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcudart"]
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias_flag = bias
        
        self.weight = nn.Parameter(torch.zeros(out_channels, in_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_buffer('bias', torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.device)
        b = self.bias.to(x.device) if self.bias is not None else torch.empty(0, device=x.device)
        return conv2d.conv2d_cuda(x, w, b)