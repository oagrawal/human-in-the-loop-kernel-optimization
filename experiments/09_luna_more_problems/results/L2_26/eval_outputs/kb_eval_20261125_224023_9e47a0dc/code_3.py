import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_post_cuda(torch::Tensor conv_result, torch::Tensor add_input);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void fused_post_kernel(
    const float* conv_result,
    const float* add_input,
    float* output,
    int64_t size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (; idx < size; idx += stride) {
        float z = conv_result[idx] + add_input[idx];
        float clamp_value = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
        float h = z * clamp_value / 6.0f;
        output[idx] = z * h;
    }
}

torch::Tensor fused_post_cuda(
    torch::Tensor conv_result,
    torch::Tensor add_input) {
    auto output = torch::empty_like(conv_result);
    const int64_t size = conv_result.numel();

    constexpr int threads = 256;
    int blocks = static_cast<int>((size + threads - 1) / threads);
    if (blocks > 65535) {
        blocks = 65535;
    }

    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_result.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        size);

    return output;
}
"""

_fused_post = load_inline(
    name="fused_post_hardswish_cuda",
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
        conv_result = self.conv_transpose(x)
        return _fused_post.fused_post_cuda(conv_result, add_input)
