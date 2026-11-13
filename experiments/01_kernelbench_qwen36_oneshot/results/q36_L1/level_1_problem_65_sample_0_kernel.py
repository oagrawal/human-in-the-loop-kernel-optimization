import torch
import torch.nn as nn
import math
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int N, int C_in, int C_out, int H_in, int W_in,
    int K_h, int K_w, int H_out, int W_out,
    int pad_h, int pad_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int w_idx = idx;
    int w = w_idx % W_out; w_idx /= W_out;
    int h = w_idx % H_out; w_idx /= H_out;
    int c_out = w_idx % C_out; w_idx /= C_out;
    int n = w_idx;

    float acc = 0.0f;
    #pragma unroll
    for (int kh = 0; kh < K_h; ++kh) {
        int ih = h - K_h + 1 + kh + pad_h;
        if (ih < 0 || ih >= H_in) continue;

        #pragma unroll
        for (int kw = 0; kw < K_w; ++kw) {
            int iw = w - K_w + 1 + kw + pad_w;
            if (iw < 0 || iw >= W_in) continue;

            float x_val = x[((n * C_in) * H_in + ih) * W_in + iw];
            float w_val = w[((c_out * C_in) + 0) * K_h * K_w + kh * K_w + kw];
            acc += x_val * w_val;
        }
    }

    if (bias != nullptr) {
        acc += bias[c_out];
    }
    y[idx] = acc;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 4, "x must be 4D");
    TORCH_CHECK(w.dim() == 4, "w must be 4D");

    int N = x.size(0);
    int C_in = x.size(1);
    int H_in = x.size(2);
    int W_in = x.size(3);

    int C_out = w.size(0);
    int C_in_w = w.size(1);
    int K_h = w.size(2);
    int K_w = w.size(3);

    TORCH_CHECK(C_in == C_in_w, "Input channels must match weight channels");

    int pad_h = 0;
    int pad_w = 0;

    int H_out = (H_in - 1) - 2 * pad_h + (K_h - 1) + 1;
    int W_out = (W_in - 1) - 2 * pad_w + (K_w - 1) + 1;

    auto y = torch::empty({N, C_out, H_out, W_out}, x.options());

    const int block_size = 256;
    int total_elements = N * C_out * H_out * W_out;
    int grid_size = (total_elements + block_size - 1) / block_size;

    float* bias_ptr = bias.numel() > 0 ? bias.data_ptr<float>() : nullptr;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias_ptr, y.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in, K_h, K_w, H_out, W_out, pad_h, pad_w
    );

    return y;
}
"""

cpp_source = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
"""

custom_ops = load_inline(
    name="conv_transpose2d_cuda",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_transpose2d_cuda"],
    verbose=True,
    extra_cflags=[""],
    extra_ldflags=[""],
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

        # Manual weight initialization to replicate nn.ConvTranspose2d behavior
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        
        if bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            self.bias = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Prepare bias tensor for the CUDA kernel
        bias_tensor = self.bias if self.bias is not None else torch.empty(0, device=x.device)
        
        # Call the custom CUDA operator
        return custom_ops.conv_transpose2d_cuda(x, self.weight, bias_tensor)