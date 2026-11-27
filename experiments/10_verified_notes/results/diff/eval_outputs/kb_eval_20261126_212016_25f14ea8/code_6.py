import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nchw(torch::Tensor y, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_tanh_nchw_spatial_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int spatial_size,
    int total)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) {
        return;
    }

    const int n = p / spatial_size;
    const int spatial_idx = p - n * spatial_size;
    const int image_offset = n * channels * spatial_size;

    float v = INFINITY;
    for (int c = 0; c < channels; ++c) {
        v = fminf(v, y[image_offset + c * spatial_size + spatial_idx] + bias[c]);
    }

    out[p] = tanhf(tanhf(v));
}

torch::Tensor fused_min_tanh_nchw(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be a 4D tensor");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous NCHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int n = static_cast<int>(y.size(0));
    const int channels = static_cast<int>(y.size(1));
    const int h = static_cast<int>(y.size(2));
    const int w = static_cast<int>(y.size(3));
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int spatial_size = h * w;
    const int total = n * spatial_size;
    auto out = torch::empty({n, 1, h, w}, y.options());

    constexpr int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    min_tanh_nchw_spatial_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial_size,
        total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="nchw_fused_min_tanh",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_min_tanh_nchw"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        # Keep the convolution weights and activations in contiguous NCHW layout.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self._postprocess = _get_extension()

    def forward(self, x):
        x = x.contiguous()
        y = self.conv._conv_forward(x, self.conv.weight, None)
        return self._postprocess.fused_min_tanh_nchw(y, self.conv.bias)
