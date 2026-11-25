import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor input);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int channels,
    int plane_size)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (p >= plane_size) {
        return;
    }

    const int base = n * channels * plane_size + p;
    float m = input[base];

    for (int c = 1; c < channels; ++c) {
        const float v = input[base + c * plane_size];
        // Match the NaN-propagating behavior of torch.min.
        if (isnan(v)) {
            m = v;
        } else if (!isnan(m) && v < m) {
            m = v;
        }
    }

    output[n * plane_size + p] = tanhf(tanhf(m));
}

torch::Tensor fused_min_tanh(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape (N, C, H, W)");

    const int n = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int h = static_cast<int>(input.size(2));
    const int w = static_cast<int>(input.size(3));
    const int plane_size = h * w;

    auto output = torch::empty({n, 1, h, w}, input.options());

    constexpr int threads = 256;
    const dim3 blocks((plane_size + threads - 1) / threads, n);
    min_tanh_kernel<<<blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(input.get_device()).stream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            plane_size);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_FUSED_EXT = None


def _get_fused_ext():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_min_tanh_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_min_tanh"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.fused_ext = _get_fused_ext()

    def forward(self, x):
        return self.fused_ext.fused_min_tanh(self.conv(x))
