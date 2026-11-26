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

// The residual is loaded coalesced along spatial positions and transposed
// through shared memory. Convolution/output rows use aligned float4 accesses
// wherever possible; unaligned row prefixes and tails are handled scalarly.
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

    const long long bx = (long long)blockIdx.x;
    const long long n = bx / spatial_tiles;
    const long long s0 = (bx % spatial_tiles) * 32;
    const long long c0 = (long long)blockIdx.y * 32;
    const int tid = threadIdx.x;

    // Each thread loads four residual values with neighboring lanes accessing
    // neighboring spatial positions, preserving the original coalesced pattern.
    float scalar_values[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int u = tid + q * 256;

        const int sl = u / 32;
        const int cl = u % 32;
        const long long s = s0 + sl;
        const long long c = c0 + cl;

        const int add_cl = u / 32;
        const int add_sl = u % 32;
        const long long add_c = c0 + add_cl;
        const long long add_s = s0 + add_sl;

        if (n < batch && add_s < spatial && add_c < channels) {
            const long long add_idx =
                (n * channels + add_c) * spatial + add_s;
            add_tile[add_sl][add_cl] = add[add_idx];
        }

        // Load scalar convolution values only for elements outside the
        // aligned float4 region of their row.
        scalar_values[q] = 0.0f;
        if (n < batch && s < spatial && c < channels) {
            const long long row_start = (n * spatial + s) * channels;
            const int misalignment = (int)((row_start + c0) & 3LL);
            const long long vec_begin = c0 + ((4 - misalignment) & 3);
            long long limit = c0 + 32;
            if (limit > channels) {
                limit = channels;
            }
            long long vec_end = vec_begin;
            if (vec_begin <= limit) {
                vec_end = vec_begin + ((limit - vec_begin) / 4) * 4;
            }

            if (c < vec_begin || c >= vec_end) {
                scalar_values[q] = conv[row_start + c];
            }
        }
    }

    // One thread owns one spatial position and one four-channel vector slot.
    const int sl_vec = tid / 8;
    const int vec_group = tid % 8;
    const long long s_vec = s0 + sl_vec;

    float4 conv_vec;
    conv_vec.x = conv_vec.y = conv_vec.z = conv_vec.w = 0.0f;
    long long vec_c = c0;
    bool vec_valid = false;

    if (n < batch && s_vec < spatial) {
        const long long row_start = (n * spatial + s_vec) * channels;
        const int misalignment = (int)((row_start + c0) & 3LL);
        const long long vec_begin = c0 + ((4 - misalignment) & 3);
        long long limit = c0 + 32;
        if (limit > channels) {
            limit = channels;
        }

        vec_c = vec_begin + (long long)vec_group * 4;
        if (vec_c + 3 < limit) {
            const long long idx = row_start + vec_c;
            conv_vec = *reinterpret_cast<const float4*>(conv + idx);
            vec_valid = true;
        }
    }

    __syncthreads();

    if (vec_valid) {
        const int cl = (int)(vec_c - c0);
        float4 result;
        result.x = activate_value((conv_vec.x + bias[vec_c]) +
                                  add_tile[sl_vec][cl]);
        result.y = activate_value((conv_vec.y + bias[vec_c + 1]) +
                                  add_tile[sl_vec][cl + 1]);
        result.z = activate_value((conv_vec.z + bias[vec_c + 2]) +
                                  add_tile[sl_vec][cl + 2]);
        result.w = activate_value((conv_vec.w + bias[vec_c + 3]) +
                                  add_tile[sl_vec][cl + 3]);

        const long long out_idx =
            (n * spatial + s_vec) * channels + vec_c;
        *reinterpret_cast<float4*>(out + out_idx) = result;
    }

    // Scalar handling for unaligned prefixes and channel/tile tails.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int u = tid + q * 256;
        const int sl = u / 32;
        const int cl = u % 32;
        const long long s = s0 + sl;
        const long long c = c0 + cl;

        if (n < batch && s < spatial && c < channels) {
            const long long row_start = (n * spatial + s) * channels;
            const int misalignment = (int)((row_start + c0) & 3LL);
            const long long vec_begin = c0 + ((4 - misalignment) & 3);
            long long limit = c0 + 32;
            if (limit > channels) {
                limit = channels;
            }
            long long vec_end = vec_begin;
            if (vec_begin <= limit) {
                vec_end = vec_begin + ((limit - vec_begin) / 4) * 4;
            }

            if (c < vec_begin || c >= vec_end) {
                const float y =
                    (scalar_values[q] + bias[c]) + add_tile[sl][cl];
                const long long out_idx =
                    (n * spatial + s) * channels + c;
                out[out_idx] = activate_value(y);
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
        (unsigned int)(batch * spatial_tiles),
        (unsigned int)channel_tiles,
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
    name="conv_transpose3d_layout_fused_epilogue_float4",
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
