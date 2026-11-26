import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_hswish_cuda(torch::Tensor a, torch::Tensor b);

torch::Tensor fused_add_hswish(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        a.scalar_type() == torch::kFloat32 &&
        b.scalar_type() == torch::kFloat32,
        "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(
        a.is_contiguous() && b.is_contiguous(),
        "inputs must be contiguous");
    return fused_add_hswish_cuda(a, b);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_add_hswish_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t n) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float z = a[i] + b[i];
        const float gate = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
        out[i] = z * (z * gate);
    }
}

torch::Tensor fused_add_hswish_cuda(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty_like(a);
    const int64_t n = a.numel();

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    fused_add_hswish_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        n);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_FUSED_EXTENSION = None


def _get_fused_extension():
    global _FUSED_EXTENSION
    if _FUSED_EXTENSION is None:
        _FUSED_EXTENSION = load_inline(
            name="fused_add_hswish_ext",
            cpp_sources=[_CPP_SOURCE],
            cuda_sources=[_CUDA_SOURCE],
            functions=["fused_add_hswish"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXTENSION


class ModelNew(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        bias_shape,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        )
        # Retained for equivalence with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose(x)
        return _get_fused_extension().fused_add_hswish(conv, add_input)
