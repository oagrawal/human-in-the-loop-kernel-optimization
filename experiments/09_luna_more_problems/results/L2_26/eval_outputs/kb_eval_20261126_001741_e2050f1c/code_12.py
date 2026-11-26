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
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// The shared tile transposes residual loads from [channel, spatial] to
// [spatial, channel]. Each thread computes four adjacent channels at one
// spatial position, allowing aligned groups to use float4 global accesses.
__global__ void fused_epilogue_tiled(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long batch,
    long long channels,
    long long spatial,
    long long spatial_tiles)
{
    __shared__ float add_tile[32][33];

    const long long bx = static_cast<long long>(blockIdx.x);
    const long long n = bx / spatial_tiles;
    const long long s0 = (bx % spatial_tiles) * 32;
    const long long c0 = static_cast<long long>(blockIdx.y) * 32;

    const int tid = threadIdx.x;

    // Load the residual tile coalesced along its physically contiguous
    // spatial dimension.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int u = tid + q * 256;
        const int add_cl = u / 32;
        const int add_sl = u % 32;
        const long long s = s0 + add_sl;
        const long long c = c0 + add_cl;

        if (n < batch && s < spatial && c < channels) {
            const long long add_idx =
                (n * channels + c) * spatial + s;
            add_tile[add_sl][add_cl] = add[add_idx];
        }
    }

    __syncthreads();

    // Eight channel groups per spatial position; each group contains four
    // adjacent channels. A CTA covers a 32x32 spatial/channel tile.
    const int sl = tid / 8;
    const int group = tid % 8;
    const int local_c = group * 4;
    const long long s = s0 + sl;
    const long long c = c0 + local_c;

    if (n < batch && s < spatial && c < channels) {
        const long long idx = (n * spatial + s) * channels + c;
        const bool full_group = (c + 3 < channels);
        const bool aligned = ((idx & 3LL) == 0);

        if (full_group && aligned) {
            const float4 cv =
                *reinterpret_cast<const float4*>(conv + idx);
            const float4 bv =
                *reinterpret_cast<const float4*>(bias + c);

            const float y0 = (cv.x + bv.x) + add_tile[sl][local_c + 0];
            const float y1 = (cv.y + bv.y) + add_tile[sl][local_c + 1];
            const float y2 = (cv.z + bv.z) + add_tile[sl][local_c + 2];
            const float y3 = (cv.w + bv.w) + add_tile[sl][local_c + 3];

            const float4 result = make_float4(
                activate_value(y0),
                activate_value(y1),
                activate_value(y2),
                activate_value(y3));
            *reinterpret_cast<float4*>(out + idx) = result;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long ck = c + k;
                if (ck < channels) {
                    const long long scalar_idx = idx + k;
                    const float y =
                        (conv[scalar_idx] + bias[ck]) +
                        add_tile[sl][local_c + k];
                    out[scalar_idx] = activate_value(y);
                }
            }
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
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5,
                "inputs must be 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "conv must be channels_last_3d contiguous");
    TORCH_CHECK(add.is_contiguous(), "add must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const long long batch = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial = conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match output channels");

    auto out = torch::empty_like(conv);
    if (conv.numel() == 0) {
        return out;
    }

    const long long spatial_tiles = (spatial + 31) / 32;
    const long long channel_tiles = (channels + 31) / 32;
    const dim3 grid(
        static_cast<unsigned int>(batch * spatial_tiles),
        static_cast<unsigned int>(channel_tiles),
        1);

    fused_epilogue_tiled<<<grid, 256, 0,
        at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            batch,
            channels,
            spatial,
            spatial_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_layout_fused_epilogue_vec4",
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

        self.conv_transpose.weight.data = (
            self.conv_transpose.weight.detach().contiguous(
                memory_format=torch.channels_last_3d
            )
        )

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x_cl = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_cl,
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
