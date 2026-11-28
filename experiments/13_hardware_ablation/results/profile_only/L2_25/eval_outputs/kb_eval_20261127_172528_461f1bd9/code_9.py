import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

void fused_post_cuda(
    const torch::Tensor& conv,
    const torch::Tensor& bias,
    torch::Tensor& output,
    int n, int c, int h, int w);

torch::Tensor fused_post(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda(), "conv must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(conv.is_contiguous(), "conv must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const int n = static_cast<int>(conv.size(0));
    const int c = static_cast<int>(conv.size(1));
    const int h = static_cast<int>(conv.size(2));
    const int w = static_cast<int>(conv.size(3));

    auto output = torch::empty({n, 1, h, w}, conv.options());
    fused_post_cuda(conv, bias, output, n, c, h, w);
    return output;
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_post_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int c, int h, int w, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int spatial = h * w;
    const int batch_idx = idx / spatial;
    const int spatial_idx = idx - batch_idx * spatial;
    const int batch_base = batch_idx * c * spatial;

    float minimum = CUDART_INF_F;
    for (int channel = 0; channel < c; ++channel) {
        const float value =
            conv[batch_base + channel * spatial + spatial_idx] + bias[channel];

        // Match the NaN propagation behavior of a channel-wise minimum.
        if (isnan(value)) {
            minimum = value;
            break;
        }
        minimum = fminf(minimum, value);
    }

    output[idx] = tanhf(tanhf(minimum));
}

void fused_post_cuda(
    const torch::Tensor& conv,
    const torch::Tensor& bias,
    torch::Tensor& output,
    int n, int c, int h, int w) {
    const int total = n * h * w;
    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        c, h, w, total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_FUSED_EXT = None


def _get_fused_ext():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_conv_min_tanh_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_post"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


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
        conv = conv.contiguous()
        return _get_fused_ext().fused_post(conv, self.conv.bias.contiguous())
