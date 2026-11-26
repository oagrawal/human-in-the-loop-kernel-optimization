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

__device__ __forceinline__ float silu_value(float y) {
    const float h = fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// A CTA transposes a 64-spatial by 32-channel tile from channels-last
// convolution layout into contiguous channel-first output layout.
__global__ void fused_layout_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_volume)
{
    __shared__ float tile[64][33];

    const long long channel_base = (long long)blockIdx.x * 32;
    const long long spatial_base = (long long)blockIdx.y * 64;
    const long long batch = (long long)blockIdx.z;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Load the channels-last convolution tile with adjacent channels
    // accessed by adjacent threads.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long long s = spatial_base + (long long)ty * 4 + k;
        const long long c = channel_base + tx;
        float value = 0.0f;
        if (s < spatial_volume && c < channels) {
            value = conv[(batch * spatial_volume + s) * channels + c];
        }
        tile[ty * 4 + k][tx] = value;
    }

    __syncthreads();

    // Each output thread handles four adjacent spatial values.
    const int tid = ty * 32 + tx;
    const int c_local = tid >> 4;
    const int spatial_group = tid & 15;
    const long long c = channel_base + c_local;
    const long long s0 = spatial_base + (long long)spatial_group * 4;

    if (c >= channels || s0 >= spatial_volume) {
        return;
    }

    const long long output_index =
        (batch * channels + c) * spatial_volume + s0;

    if (s0 + 3 < spatial_volume && (output_index & 3LL) == 0) {
        const float b = bias[c];
        const float v0 = tile[spatial_group * 4 + 0][c_local] + b;
        const float v1 = tile[spatial_group * 4 + 1][c_local] + b;
        const float v2 = tile[spatial_group * 4 + 2][c_local] + b;
        const float v3 = tile[spatial_group * 4 + 3][c_local] + b;

        const float4 add4 =
            reinterpret_cast<const float4*>(add + output_index)[0];

        float4 result;
        result.x = silu_value(v0 + add4.x);
        result.y = silu_value(v1 + add4.y);
        result.z = silu_value(v2 + add4.z);
        result.w = silu_value(v3 + add4.w);
        reinterpret_cast<float4*>(out + output_index)[0] = result;
    } else {
        const float b = bias[c];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long s = s0 + k;
            if (s < spatial_volume) {
                const long long idx = output_index + k;
                float y = tile[spatial_group * 4 + k][c_local] + b;
                y = y + add[idx];
                out[idx] = silu_value(y);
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
    TORCH_CHECK(bias.numel() == channels, "bias size must match channel count");

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    if (out.numel() == 0) {
        return out;
    }

    const dim3 threads(32, 16);
    const dim3 blocks(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial_volume + 63) / 64),
        static_cast<unsigned int>(batch_size));

    fused_layout_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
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
    name="conv_transpose3d_channels_last_vectorized_epilogue",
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
        conv = conv.contiguous(memory_format=torch.channels_last_3d)
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
