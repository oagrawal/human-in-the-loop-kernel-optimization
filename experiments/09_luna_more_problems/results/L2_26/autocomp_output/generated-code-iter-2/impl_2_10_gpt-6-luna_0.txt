import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
#include <torch/extension.h>
#include <cstdint>

torch::Tensor fused_post(
    torch::Tensor conv_output,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial);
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
    int64_t channels,
    int64_t spatial) {
    const int64_t slice = static_cast<int64_t>(blockIdx.y);
    const int64_t s =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (s < spatial) {
        const int64_t i = slice * spatial + s;

        const float conv_with_bias = conv_output[i] + conv_bias[slice % channels];
        const float z = conv_with_bias + add_input[i];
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
    int64_t spatial) {
    auto output = torch::empty_like(conv_output);

    const int64_t batch = conv_output.size(0);
    constexpr int threads = 256;

    if (batch == 0 || channels == 0 || spatial == 0) {
        return output;
    }

    const dim3 blocks(
        static_cast<unsigned int>((spatial + threads - 1) / threads),
        static_cast<unsigned int>(batch * channels));

    fused_post_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        add_input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial);

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_convtranspose_post_ops",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_post"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Performs a 3D transposed convolution, adds an input tensor, and applies
    the original fused post-operation.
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
        # Retained to match the original module parameters.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        conv = self.conv_transpose

        # Defer the convolution's channel-bias addition to the fused post-op.
        conv_output = F.conv_transpose3d(
            x,
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.output_padding,
            conv.groups,
            conv.dilation,
        )

        channels = conv_output.size(1)
        spatial = conv_output.size(2) * conv_output.size(3) * conv_output.size(4)

        return _fused_post_module.fused_post(
            conv_output,
            add_input,
            conv.bias,
            channels,
            spatial,
        )
