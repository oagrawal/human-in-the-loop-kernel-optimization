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
#include <stdint.h>

__device__ __forceinline__ float epilogue_value(
    float conv_value,
    float bias_value,
    float add_value) {
    float y = conv_value + bias_value;
    y = y + add_value;
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// The convolution and add input are both loaded as spatial-by-channel tiles.
// Each tile is transposed in shared memory before writing contiguous NCDHW.
__global__ void fused_transpose_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial,
    long long batch_count,
    long long depth,
    long long height,
    long long width,
    long long add_stride0,
    long long add_stride1,
    long long add_stride2,
    long long add_stride3,
    long long add_stride4,
    bool add_channels_last) {
    __shared__ float conv_tile[32][33];
    __shared__ float add_tile[32][33];

    const long long n = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const long long spatial_in = (long long)blockIdx.y * 32 + ty;
    const long long channel_in = (long long)blockIdx.x * 32 + tx * 4;

    if (spatial_in < spatial && channel_in < channels) {
        const long long conv_idx =
            (n * spatial + spatial_in) * channels + channel_in;

        if ((channels & 3LL) == 0 && channel_in + 3 < channels) {
            const float4 v =
                *reinterpret_cast<const float4*>(conv + conv_idx);
            conv_tile[ty][tx * 4 + 0] = v.x;
            conv_tile[ty][tx * 4 + 1] = v.y;
            conv_tile[ty][tx * 4 + 2] = v.z;
            conv_tile[ty][tx * 4 + 3] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long c = channel_in + k;
                if (c < channels) {
                    conv_tile[ty][tx * 4 + k] = conv[conv_idx + k];
                }
            }
        }

        long long add_base;
        if (add_channels_last) {
            // Flattened spatial positions are contiguous in channels-last
            // storage, while channel values are adjacent.
            add_base = n * add_stride0
                     + spatial_in * add_stride4
                     + channel_in * add_stride1;
        } else {
            // Decode the flattened spatial coordinate for arbitrary strides.
            const long long d = spatial_in / (height * width);
            const long long rem = spatial_in - d * height * width;
            const long long h = rem / width;
            const long long w = rem - h * width;
            add_base = n * add_stride0
                     + channel_in * add_stride1
                     + d * add_stride2
                     + h * add_stride3
                     + w * add_stride4;
        }

        if (add_channels_last &&
            add_stride1 == 1 &&
            (channels & 3LL) == 0 &&
            channel_in + 3 < channels &&
            ((reinterpret_cast<uintptr_t>(add + add_base) & 15U) == 0U)) {
            const float4 a =
                *reinterpret_cast<const float4*>(add + add_base);
            add_tile[ty][tx * 4 + 0] = a.x;
            add_tile[ty][tx * 4 + 1] = a.y;
            add_tile[ty][tx * 4 + 2] = a.z;
            add_tile[ty][tx * 4 + 3] = a.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long c = channel_in + k;
                if (c < channels) {
                    add_tile[ty][tx * 4 + k] =
                        add[add_base + (long long)k * add_stride1];
                }
            }
        }
    }

    __syncthreads();

    const long long channel_out = (long long)blockIdx.x * 32 + ty;
    const long long spatial_out = (long long)blockIdx.y * 32 + tx * 4;

    if (channel_out < channels) {
        const float b = bias[channel_out];

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long s = spatial_out + k;
            if (s < spatial) {
                const long long idx =
                    n * channels * spatial + channel_out * spatial + s;
                const float cv = conv_tile[tx * 4 + k][ty];
                const float av = add_tile[tx * 4 + k][ty];
                out[idx] = epilogue_value(cv, b, av);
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
                "conv and add must be 5D tensors");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.stride(1) == 1,
                "conv must use channels-last 3D storage");
    TORCH_CHECK(bias.numel() == conv.size(1),
                "bias size must match channel count");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_count = conv.size(0);
    const long long channels = conv.size(1);
    const long long depth = conv.size(2);
    const long long height = conv.size(3);
    const long long width = conv.size(4);
    const long long spatial = depth * height * width;

    auto out = torch::empty_like(add, torch::MemoryFormat::Contiguous);
    if (batch_count == 0 || channels == 0 || spatial == 0) {
        return out;
    }

    const bool add_channels_last =
        add.is_contiguous(at::MemoryFormat::ChannelsLast3d);

    const dim3 block(8, 32);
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
            batch_count,
            depth,
            height,
            width,
            add.stride(0),
            add.stride(1),
            add.stride(2),
            add.stride(3),
            add.stride(4),
            add_channels_last);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""


_fused_epilogue = load_inline(
    name="conv_transpose3d_fused_add_layout_epilogue",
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

        conv = conv.contiguous(memory_format=torch.channels_last_3d)

        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
