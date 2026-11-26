import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    return fused_epilogue_cuda(conv, add, bias);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Transpose a tile from physical [spatial, channel] order to
// contiguous [channel, spatial] output order while applying the epilogue.
__global__ void fused_layout_epilogue_kernel(
    const __half* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_volume)
{
    __shared__ float tile[32][33];

    const long long channel_base = (long long)blockIdx.x * 32;
    const long long spatial_base = (long long)blockIdx.y * 32;
    const long long batch = (long long)blockIdx.z;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Load the channels-last convolution output into a tile.
    for (int j = 0; j < 4; ++j) {
        const long long s = spatial_base + ty + j * 8;
        const long long c = channel_base + tx;
        float value = 0.0f;
        if (s < spatial_volume && c < channels) {
            const long long idx = (batch * spatial_volume + s) * channels + c;
            value = __half2float(conv[idx]);
        }
        tile[ty + j * 8][tx] = value;
    }

    __syncthreads();

    // Read the transposed tile and write contiguous NCDHW output.
    for (int j = 0; j < 4; ++j) {
        const long long c = channel_base + ty + j * 8;
        const long long s = spatial_base + tx;
        if (c < channels && s < spatial_volume) {
            const float conv_value = tile[tx][ty + j * 8];
            const long long output_index =
                (batch * channels + c) * spatial_volume + s;

            float y = conv_value + bias[c];
            y = y + add[output_index];
            const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
            out[output_index] = y * (h * (1.0f / 6.0f));
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kHalf,
                "conv must be float16");
    TORCH_CHECK(add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "add and bias must be float32");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be contiguous in channels-last 3D format");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_size = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial_volume =
        conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    // torch::empty uses contiguous format by default; keep the result FP32.
    auto out = torch::empty(
        conv.sizes(),
        conv.options().dtype(at::kFloat));

    if (out.numel() == 0) {
        return out;
    }

    const dim3 threads(32, 8);
    const dim3 blocks(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial_volume + 31) / 32),
        static_cast<unsigned int>(batch_size));

    const __half* conv_ptr =
        reinterpret_cast<const __half*>(conv.data_ptr<at::Half>());

    fused_layout_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_ptr,
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial_volume);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_fp16_fused_epilogue",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_epilogue"],
    verbose=False,
)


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
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        x = x.to(dtype=torch.float16).contiguous(
            memory_format=torch.channels_last_3d
        )
        weight = self.conv_transpose.weight.to(dtype=torch.float16)

        conv = F.conv_transpose3d(
            x,
            weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        conv = conv.contiguous(memory_format=torch.channels_last_3d)

        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
