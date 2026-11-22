import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor bias_min_tanh_cuda(torch::Tensor x, torch::Tensor bias);

torch::Tensor bias_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == x.size(1),
                "bias must have shape [C]");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    return bias_min_tanh_cuda(x, bias);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void bias_min_tanh_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels)
{
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total) {
        return;
    }

    const int64_t n = p / spatial;
    const int64_t s = p - n * spatial;
    const int64_t base = n * channels * spatial + s;

    float minimum = x[base] + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value = x[base + static_cast<int64_t>(c) * spatial] + bias[c];
        if (isnan(value)) {
            minimum = value;
            break;
        }
        if (value < minimum) {
            minimum = value;
        }
    }

    out[p] = tanhf(tanhf(minimum));
}

torch::Tensor bias_min_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t spatial = h * w;
    const int64_t total = n * spatial;

    auto out = torch::empty({n, 1, h, w}, x.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    bias_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        spatial,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="conv_bias_min_double_tanh",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["bias_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_ops.bias_min_tanh(conv, self.conv.bias)
