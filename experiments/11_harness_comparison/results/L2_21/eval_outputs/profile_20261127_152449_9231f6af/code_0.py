import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_affine_sigmoid_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void affine_sigmoid_kernel(
    float* x,
    const float* bias,
    const float* scale,
    int64_t spatial,
    int64_t channels)
{
    // Each grid-y entry represents one batch/channel plane.
    const int64_t plane = blockIdx.y;
    const int64_t c = plane % channels;
    const int64_t offset =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (offset < spatial) {
        const int64_t i = plane * spatial + offset;
        const float v = (x[i] + bias[c]) * scale[c];
        x[i] = 1.0f / (1.0f + expf(-v));
    }
}

torch::Tensor fused_affine_sigmoid_cuda(
    torch::Tensor x,
    torch::Tensor bias,
    torch::Tensor scale)
{
    TORCH_CHECK(x.is_cuda() && bias.is_cuda() && scale.is_cuda(),
                "x, bias, and scale must be CUDA tensors");
    TORCH_CHECK(x.device() == bias.device() && x.device() == scale.device(),
                "x, bias, and scale must be on the same device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat &&
                scale.scalar_type() == at::kFloat,
                "x, bias, and scale must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && bias.is_contiguous() &&
                scale.is_contiguous(),
                "x, bias, and scale must be contiguous");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D NCHW tensor");

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    TORCH_CHECK(bias.numel() == channels && scale.numel() == channels,
                "bias and scale must contain one value per channel");

    c10::cuda::CUDAGuard device_guard(x.device());
    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial + threads - 1) / threads),
        static_cast<unsigned int>(batch * channels));

    affine_sigmoid_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(),
            bias.data_ptr<float>(),
            scale.data_ptr<float>(),
            spatial,
            channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x;
}
"""

_fused_ops = load_inline(
    name="modelnew_fused_affine_sigmoid",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_affine_sigmoid_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
        x = _fused_ops.fused_affine_sigmoid_cuda(x, self.bias, self.scale)
        return self.group_norm(x)
