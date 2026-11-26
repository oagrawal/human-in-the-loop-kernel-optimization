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

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Transpose a [spatial, channels] tile from channels-last convolution output
// while adding the NCHW residual and channel bias into contiguous NCHW output.
__global__ void fused_epilogue_transpose_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial)
{
    constexpr int TILE = 32;
    __shared__ float tile[TILE][TILE + 1];

    const long long n = blockIdx.z;

    // Load convolution values coalesced across channels.
    #pragma unroll
    for (int j = 0; j < TILE; j += blockDim.y) {
        const long long s =
            (long long)blockIdx.y * TILE + threadIdx.y + j;
        const long long c =
            (long long)blockIdx.x * TILE + threadIdx.x;

        if (s < spatial && c < channels) {
            tile[threadIdx.y + j][threadIdx.x] =
                conv[(n * spatial + s) * channels + c];
        }
    }

    __syncthreads();

    // Read the tile transposed so stores are coalesced across spatial values.
    #pragma unroll
    for (int j = 0; j < TILE; j += blockDim.y) {
        const long long c =
            (long long)blockIdx.x * TILE + threadIdx.y + j;
        const long long s =
            (long long)blockIdx.y * TILE + threadIdx.x;

        if (c < channels && s < spatial) {
            const long long out_idx = (n * channels + c) * spatial + s;
            const float conv_value = tile[threadIdx.x][threadIdx.y + j];
            const float y = (conv_value + bias[c]) + add[out_idx];
            out[out_idx] = activate_value(y);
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
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long n = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels, "bias size must match output channels");

    auto out = torch::empty(
        conv.sizes(),
        conv.options().memory_format(at::MemoryFormat::Contiguous));

    if (out.numel() == 0) {
        return out;
    }

    constexpr int TILE = 32;
    constexpr int THREADS_Y = 8;
    const dim3 threads(TILE, THREADS_Y);
    const dim3 blocks(
        (unsigned int)((channels + TILE - 1) / TILE),
        (unsigned int)((spatial + TILE - 1) / TILE),
        (unsigned int)n);

    fused_epilogue_transpose_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_fused_epilogue",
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

        # Store the transposed-convolution filter in channels_last_3d format.
        self.conv_transpose.weight.data = self.conv_transpose.weight.data.to(
            memory_format=torch.channels_last_3d
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.to(memory_format=torch.channels_last_3d)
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
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
