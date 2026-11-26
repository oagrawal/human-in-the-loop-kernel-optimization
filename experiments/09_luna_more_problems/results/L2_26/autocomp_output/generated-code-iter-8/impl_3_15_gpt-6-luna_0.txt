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
#include <cstdint>

__device__ __forceinline__ float activate_value(float y) {
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__device__ __forceinline__ bool is_aligned_16(const float* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

// Conv/output use [N, spatial, C] layout. Residual uses contiguous
// [N, C, spatial] layout. Each CTA covers a 32x32 tile.
__global__ void fused_epilogue_tiled_vectorized(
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

    // Conv/output mapping: each thread owns four adjacent channels
    // at one spatial position.
    const int conv_sl = tid / 8;
    const int conv_cg = tid % 8;
    const long long conv_s = s0 + conv_sl;
    const long long conv_c = c0 + conv_cg * 4;
    float conv_values[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n < batch && conv_s < spatial && conv_c < channels) {
        const long long idx = (n * spatial + conv_s) * channels + conv_c;
        const float* p = conv + idx;

        if (conv_c + 3 < channels && is_aligned_16(p)) {
            const float4 v = *reinterpret_cast<const float4*>(p);
            conv_values[0] = v.x;
            conv_values[1] = v.y;
            conv_values[2] = v.z;
            conv_values[3] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (conv_c + k < channels) {
                    conv_values[k] = conv[idx + k];
                }
            }
        }
    }

    // Residual mapping: each thread loads four adjacent spatial values
    // for one channel, then scatters them into the transposed shared tile.
    const int add_c_local = tid / 8;
    const int add_s_group = (tid % 8) * 4;
    const long long add_c = c0 + add_c_local;
    const long long add_s = s0 + add_s_group;

    if (n < batch && add_c < channels && add_s < spatial) {
        const long long idx = (n * channels + add_c) * spatial + add_s;
        const float* p = add + idx;

        if (add_s + 3 < spatial && is_aligned_16(p)) {
            const float4 v = *reinterpret_cast<const float4*>(p);
            add_tile[add_s_group + 0][add_c_local] = v.x;
            add_tile[add_s_group + 1][add_c_local] = v.y;
            add_tile[add_s_group + 2][add_c_local] = v.z;
            add_tile[add_s_group + 3][add_c_local] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (add_s + k < spatial) {
                    add_tile[add_s_group + k][add_c_local] = add[idx + k];
                }
            }
        }
    }

    __syncthreads();

    if (n < batch && conv_s < spatial && conv_c < channels) {
        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long c = conv_c + k;
            if (c < channels) {
                // Preserve the original arithmetic order.
                const float y =
                    (conv_values[k] + bias[c]) + add_tile[conv_sl][conv_cg * 4 + k];
                result[k] = activate_value(y);
            }
        }

        const long long out_idx =
            (n * spatial + conv_s) * channels + conv_c;
        float* p = out + out_idx;

        if (conv_c + 3 < channels && is_aligned_16(p)) {
            float4 v;
            v.x = result[0];
            v.y = result[1];
            v.z = result[2];
            v.w = result[3];
            *reinterpret_cast<float4*>(p) = v;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (conv_c + k < channels) {
                    out[out_idx + k] = result[k];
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
        (unsigned int)(batch * spatial_tiles),
        (unsigned int)channel_tiles,
        1);

    fused_epilogue_tiled_vectorized<<<grid, 256, 0,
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
    name="conv_transpose3d_layout_fused_epilogue_vectorized",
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
