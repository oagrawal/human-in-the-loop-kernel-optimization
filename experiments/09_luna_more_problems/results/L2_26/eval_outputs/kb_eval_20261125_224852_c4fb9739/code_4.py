import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_post_cuda(
    torch::Tensor conv_result,
    torch::Tensor conv_bias,
    torch::Tensor add_input);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void fused_post_kernel(
    const float* conv_result,
    const float* conv_bias,
    const float* add_input,
    float* output,
    int64_t size,
    int64_t channels,
    int64_t spatial_size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (; idx < size; idx += stride) {
        int64_t channel = (idx / spatial_size) % channels;

        // Match the original order: convolution result + bias, then add_input.
        float z = (conv_result[idx] + conv_bias[channel]) + add_input[idx];
        float clamp_value = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
        float h = z * clamp_value / 6.0f;
        output[idx] = z * h;
    }
}

torch::Tensor fused_post_cuda(
    torch::Tensor conv_result,
    torch::Tensor conv_bias,
    torch::Tensor add_input) {
    auto output = torch::empty_like(conv_result);
    const int64_t size = conv_result.numel();

    if (size == 0) {
        return output;
    }

    const int64_t channels = conv_result.size(1);
    const int64_t spatial_size =
        conv_result.size(2) * conv_result.size(3) * conv_result.size(4);

    constexpr int threads = 256;
    int blocks = static_cast<int>((size + threads - 1) / threads);
    if (blocks > 65535) {
        blocks = 65535;
    }

    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_result.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        channels,
        spatial_size);

    return output;
}
"""

_fused_post = load_inline(
    name="fused_post_hardswish_bias_cuda",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_post_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    3D transposed convolution followed by an add and HardSwish-based product.
    The convolution bias addition is fused into the custom post-processing kernel.
    """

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
        # Retained to match the original module; it is unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose
        conv_result = F.conv_transpose3d(
            x,
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.output_padding,
            conv.groups,
            conv.dilation,
        )
        return _fused_post.fused_post_cuda(
            conv_result,
            conv.bias,
            add_input,
        )
