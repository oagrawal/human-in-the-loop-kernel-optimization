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

constexpr int TILE_S = 32;
constexpr int TILE_C = 32;
constexpr int TILE_ELEMS = TILE_S * TILE_C;
constexpr int THREADS = 256;

__global__ void tiled_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_volume,
    long long spatial_tiles,
    long long tiles_per_batch)
{
    // The shared-memory padding avoids bank conflicts when the tile is
    // consumed with spatial positions as the contiguous dimension.
    __shared__ float tile[TILE_S][TILE_C + 1];

    const long long tile_id = static_cast<long long>(blockIdx.x);
    const long long batch = tile_id / tiles_per_batch;
    const long long within_batch = tile_id - batch * tiles_per_batch;
    const long long channel_tile = within_batch / spatial_tiles;
    const long long spatial_tile = within_batch - channel_tile * spatial_tiles;

    const long long s_base = spatial_tile * TILE_S;
    const long long c_base = channel_tile * TILE_C;

    // Load channels-last convolution values, coalesced across channels.
    for (int e = threadIdx.x; e < TILE_ELEMS; e += blockDim.x) {
        const int s_local = e / TILE_C;
        const int c_local = e % TILE_C;
        const long long s = s_base + s_local;
        const long long c = c_base + c_local;

        float value = 0.0f;
        if (s < spatial_volume && c < channels) {
            const long long conv_offset =
                ((batch * spatial_volume + s) * channels + c);
            value = conv[conv_offset];
        }
        tile[s_local][c_local] = value;
    }

    __syncthreads();

    // Consume each tile with spatial positions contiguous, matching the
    // NCDHW layout of add and output.
    for (int e = threadIdx.x; e < TILE_ELEMS; e += blockDim.x) {
        const int c_local = e / TILE_S;
        const int s_local = e % TILE_S;
        const long long s = s_base + s_local;
        const long long c = c_base + c_local;

        if (s < spatial_volume && c < channels) {
            const long long ncdhw_offset =
                (batch * channels + c) * spatial_volume + s;

            float y = tile[s_local][c_local] + bias[c];
            y = y + add[ncdhw_offset];
            const float h =
                y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
            out[ncdhw_offset] = y * (h * (1.0f / 6.0f));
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
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d contiguous");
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

    auto out = torch::empty_like(conv, at::MemoryFormat::Contiguous);
    if (batch_size == 0 || channels == 0 || spatial_volume == 0) {
        return out;
    }

    const long long spatial_tiles = (spatial_volume + TILE_S - 1) / TILE_S;
    const long long channel_tiles = (channels + TILE_C - 1) / TILE_C;
    const long long tiles_per_batch = spatial_tiles * channel_tiles;
    const long long blocks = batch_size * tiles_per_batch;
    TORCH_CHECK(blocks <= 2147483647LL, "too many epilogue tiles");

    tiled_epilogue_kernel<<<
        static_cast<unsigned int>(blocks),
        THREADS,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            spatial_volume,
            spatial_tiles,
            tiles_per_batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_channels_last_tiled_epilogue",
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
        # This is a no-op when the convolution already returns channels-last.
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
