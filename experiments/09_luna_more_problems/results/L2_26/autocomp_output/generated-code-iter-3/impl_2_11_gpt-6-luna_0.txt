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
#include <cuda_runtime.h>

// Read a tile from channels-last (NHWDC) storage and write the fused
// epilogue result to contiguous NCDHW storage. The shared-memory tile
// transposes the channel and spatial dimensions.
__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial,
    long long batch_count)
{
    __shared__ float tile[32][33];

    const long long n = blockIdx.z;
    if (n >= batch_count) {
        return;
    }

    // Loads are coalesced across channels in NHWDC storage.
    const long long in_channel = (long long)blockIdx.x * 32 + threadIdx.x;
    const long long in_spatial_base =
        (long long)blockIdx.y * 32 + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long s = in_spatial_base + j * 8;
        if (s < spatial && in_channel < channels) {
            const long long idx =
                (n * spatial + s) * channels + in_channel;
            tile[threadIdx.y + j * 8][threadIdx.x] = conv[idx];
        }
    }

    __syncthreads();

    // Stores are coalesced across spatial positions in NCDHW storage.
    const long long out_spatial =
        (long long)blockIdx.y * 32 + threadIdx.x;
    const long long out_channel_base =
        (long long)blockIdx.x * 32 + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long c = out_channel_base + j * 8;
        if (out_spatial < spatial && c < channels) {
            float y = tile[threadIdx.x][threadIdx.y + j * 8];
            y = y + bias[c];

            const long long idx =
                n * channels * spatial + c * spatial + out_spatial;
            y = y + add[idx];

            const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
            out[idx] = y * (h * (1.0f / 6.0f));
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(conv.dim() == 5, "conv must be a 5D tensor");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous NCDHW");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.stride(1) == 1,
                "conv must use channels-last 3D storage");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_count = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial =
        conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match channel count");

    auto out = torch::empty_like(add, torch::MemoryFormat::Contiguous);
    if (batch_count == 0 || channels == 0 || spatial == 0) {
        return out;
    }

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial + 31) / 32),
        static_cast<unsigned int>(batch_count));

    fused_transpose_epilogue_kernel<<<
        grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial,
            batch_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_fused_layout_epilogue",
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

        # Keep the transposed-convolution filter in a layout compatible with
        # channels-last 3D inputs and outputs.
        with torch.no_grad():
            self.conv_transpose.weight.data = (
                self.conv_transpose.weight.data.contiguous(
                    memory_format=torch.channels_last_3d
                )
            )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)

        conv = F.conv_transpose3d(
            x,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )

        # This is a no-op when conv_transpose3d already returned channels-last
        # storage, as intended.
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        add_input = add_input.contiguous()

        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
