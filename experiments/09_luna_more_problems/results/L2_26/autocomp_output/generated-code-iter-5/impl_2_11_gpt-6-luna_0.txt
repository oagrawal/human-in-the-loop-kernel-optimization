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

// Each CTA handles a 32-spatial-by-128-channel tile. Residual values are
// loaded in their contiguous spatial order and transposed in shared memory.
__global__ void fused_epilogue_tiled_32x128(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long batch,
    long long channels,
    long long spatial,
    long long spatial_tiles)
{
    __shared__ float add_tile[32][129];

    const long long bx = (long long)blockIdx.x;
    const long long n = bx / spatial_tiles;
    const long long s0 = (bx % spatial_tiles) * 32;
    const long long c0 = (long long)blockIdx.y * 128;
    const int tid = threadIdx.x;

    // 4096 scalar residual values per tile. Consecutive lanes load
    // consecutive spatial positions from each residual channel.
    #pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int u = tid + q * 256;
        const int ac = u / 32;
        const int as = u % 32;
        const long long s = s0 + as;
        const long long c = c0 + ac;

        if (n < batch && s < spatial && c < channels) {
            const long long add_idx = (n * channels + c) * spatial + s;
            add_tile[as][ac] = add[add_idx];
        } else {
            add_tile[as][ac] = 0.0f;
        }
    }

    __syncthreads();

    const bool channels_aligned = (channels & 3LL) == 0;

    // Each thread processes four float4 groups. The 32 groups across a row
    // cover all 128 channels in the tile.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int u = tid + q * 256;
        const int sl = u / 32;
        const int group = u % 32;
        const int local_c = group * 4;
        const long long s = s0 + sl;
        const long long c = c0 + local_c;

        if (n < batch && s < spatial && c < channels) {
            const long long conv_idx = (n * spatial + s) * channels + c;

            if (channels_aligned && c + 3 < channels) {
                const float4 cv =
                    *reinterpret_cast<const float4*>(conv + conv_idx);
                const float4 bv =
                    *reinterpret_cast<const float4*>(bias + c);

                float4 av;
                av.x = add_tile[sl][local_c + 0];
                av.y = add_tile[sl][local_c + 1];
                av.z = add_tile[sl][local_c + 2];
                av.w = add_tile[sl][local_c + 3];

                float4 ov;
                ov.x = activate_value((cv.x + bv.x) + av.x);
                ov.y = activate_value((cv.y + bv.y) + av.y);
                ov.z = activate_value((cv.z + bv.z) + av.z);
                ov.w = activate_value((cv.w + bv.w) + av.w);

                *reinterpret_cast<float4*>(out + conv_idx) = ov;
            } else {
                // Scalar handling also safely covers a channel tail and
                // channels whose row starts are not float4-aligned.
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const long long cr = c + r;
                    if (cr < channels) {
                        const float y =
                            (conv[conv_idx + r] + bias[cr]) +
                            add_tile[sl][local_c + r];
                        out[conv_idx + r] = activate_value(y);
                    }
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
    const long long spatial =
        conv.size(2) * conv.size(3) * conv.size(4);
    TORCH_CHECK(bias.numel() == channels,
                "bias size must match output channels");

    auto out = torch::empty_like(conv);
    if (conv.numel() == 0) {
        return out;
    }

    const long long spatial_tiles = (spatial + 31) / 32;
    const long long channel_tiles = (channels + 127) / 128;
    const dim3 grid(
        (unsigned int)(batch * spatial_tiles),
        (unsigned int)channel_tiles,
        1);

    fused_epilogue_tiled_32x128<<<
        grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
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
    name="conv_transpose3d_layout_fused_epilogue_32x128",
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
