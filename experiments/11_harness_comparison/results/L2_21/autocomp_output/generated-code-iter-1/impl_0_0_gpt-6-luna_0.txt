import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_epilogue_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ scale,
    int64_t spatial_size,
    int channels) {
    const int64_t spatial_idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (spatial_idx >= spatial_size) {
        return;
    }

    const int channel = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);
    const int64_t plane = static_cast<int64_t>(batch) * channels + channel;
    const int64_t idx = plane * spatial_size + spatial_idx;

    const float z = (x[idx] + bias[channel]) * scale[channel];
    x[idx] = 1.0f / (1.0f + expf(-z));
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda() && scale.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32 &&
                scale.scalar_type() == torch::kFloat32,
                "this kernel expects float32 tensors");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(bias.is_contiguous() && scale.is_contiguous(),
                "bias and scale must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int batch_size = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial_size = x.size(2) * x.size(3);

    constexpr int threads = 256;
    const int blocks_x = static_cast<int>((spatial_size + threads - 1) / threads);
    const dim3 grid(blocks_x, channels, batch_size);

    auto stream = at::cuda::getCurrentCUDAStream();
    fused_epilogue_kernel<<<grid, threads, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        spatial_size,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return x;
}
"""

_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_conv_epilogue_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_epilogue_cuda"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        num_groups,
        bias_shape,
        scale_shape,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self._fused_ext = _get_fused_extension()

    def forward(self, x):
        x = self.conv(x)
        x = self._fused_ext.fused_epilogue_cuda(x, self.bias, self.scale)
        return self.group_norm(x)
