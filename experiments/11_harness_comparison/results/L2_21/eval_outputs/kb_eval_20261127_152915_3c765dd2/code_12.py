import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_bias_scale_sigmoid(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_bias_scale_sigmoid",
        &fused_bias_scale_sigmoid,
        "Fused channel bias, scale, and sigmoid");
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstdint>

template <typename scalar_t>
__global__ void fused_bias_scale_sigmoid_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ bias,
    const scalar_t* __restrict__ scale,
    scalar_t* __restrict__ out,
    int64_t spatial_size,
    int channels) {

    const int plane = static_cast<int>(blockIdx.y);
    const int channel = plane % channels;
    const int64_t spatial_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (spatial_index < spatial_size) {
        const int64_t index =
            static_cast<int64_t>(plane) * spatial_size + spatial_index;
        const scalar_t z = (x[index] + bias[channel]) * scale[channel];
        out[index] = scalar_t(1) / (scalar_t(1) + exp(-z));
    }
}

torch::Tensor fused_bias_scale_sigmoid(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale) {

    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 4, "x must have four dimensions");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(bias.is_cuda() && scale.is_cuda(), "parameters must be CUDA tensors");
    TORCH_CHECK(bias.is_contiguous() && scale.is_contiguous(),
                "bias and scale must be contiguous");
    TORCH_CHECK(x.scalar_type() == bias.scalar_type() &&
                x.scalar_type() == scale.scalar_type(),
                "x, bias, and scale must have the same dtype");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t batches = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial_size = x.size(2) * x.size(3);
    auto out = torch::empty_like(x);

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + threads - 1) / threads),
        static_cast<unsigned int>(batches * channels));

    AT_DISPATCH_FLOATING_TYPES(
        x.scalar_type(), "fused_bias_scale_sigmoid", [&] {
            fused_bias_scale_sigmoid_kernel<scalar_t>
                <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    x.data_ptr<scalar_t>(),
                    bias.data_ptr<scalar_t>(),
                    scale.data_ptr<scalar_t>(),
                    out.data_ptr<scalar_t>(),
                    spatial_size,
                    channels);
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_pointwise_fusion = load_inline(
    name="pointwise_bias_scale_sigmoid_fusion",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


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

    def forward(self, x):
        x = self.conv(x)
        x = _pointwise_fusion.fused_bias_scale_sigmoid(
            x, self.bias, self.scale
        )
        return self.group_norm(x)
