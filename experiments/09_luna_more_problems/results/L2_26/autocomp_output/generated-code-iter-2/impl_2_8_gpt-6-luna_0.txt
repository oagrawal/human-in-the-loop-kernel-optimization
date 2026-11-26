import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_post(
    torch::Tensor conv_output,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void fused_post_kernel(
    const float* conv_output,
    const float* add_input,
    const float* conv_bias,
    float* output,
    int64_t numel,
    int64_t channels,
    int64_t spatial_size) {
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < numel) {
        // The convolution output is contiguous NCDHW.
        const int64_t c = (i / spatial_size) % channels;

        // Apply the convolution bias, residual addition, then HardSwish.
        const float z = (conv_output[i] + conv_bias[c]) + add_input[i];
        const float clipped = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
        const float h = z * clipped / 6.0f;
        output[i] = z * h;
    }
}

torch::Tensor fused_post(
    torch::Tensor conv_output,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size) {
    auto output = torch::empty_like(conv_output);
    const int64_t numel = conv_output.numel();

    if (numel == 0) {
        return output;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);

    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        add_input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        numel,
        channels,
        spatial_size);

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_convtranspose_post_ops_with_bias",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_post"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Performs a 3D transposed convolution, adds an input tensor, and applies
    HardSwish activation.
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
        # Keep the original convolution bias parameter and initialization.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose
        conv_output = F.conv_transpose3d(
            x,
            conv.weight,
            None,  # Fused into the custom post-operation kernel below.
            stride=conv.stride,
            padding=conv.padding,
            output_padding=conv.output_padding,
            groups=conv.groups,
            dilation=conv.dilation,
        )

        spatial_size = (
            conv_output.shape[2] * conv_output.shape[3] * conv_output.shape[4]
        )
        return _fused_post_module.fused_post(
            conv_output,
            add_input,
            conv.bias,
            conv_output.shape[1],
            spatial_size,
        )
