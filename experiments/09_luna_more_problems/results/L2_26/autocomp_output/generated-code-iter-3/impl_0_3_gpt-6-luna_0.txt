import math

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels);

torch::Tensor fused_epilogue(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels) {
    return fused_epilogue_cuda(conv, add, bias, channels);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float epilogue_value(
    float conv, float add, float bias) {
    const float y = (conv + bias) + add;
    const float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Load conv in its channels-last-3d layout, transpose through shared memory,
// then read add and write output in contiguous NCHW order.
__global__ void fused_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long batch,
    long long channels,
    long long depth,
    long long height,
    long long width,
    long long conv_stride_n,
    long long conv_stride_c,
    long long conv_stride_d,
    long long conv_stride_h,
    long long conv_stride_w) {

    __shared__ float tile[32][33];

    const int tx = threadIdx.x;  // channel on load, spatial on store
    const int ty = threadIdx.y;
    const long long n = blockIdx.z;
    const long long spatial = depth * height * width;
    const long long spatial_base = (long long)blockIdx.y * 32;
    const long long channel_base = (long long)blockIdx.x * 32;

    // Coalesced reads from the channels-last convolution result.
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const long long s = spatial_base + ty + j;
        const long long c = channel_base + tx;
        float value = 0.0f;

        if (n < batch && s < spatial && c < channels) {
            const long long d = s / (height * width);
            const long long rem = s - d * height * width;
            const long long h = rem / width;
            const long long w = rem - h * width;
            const long long offset =
                n * conv_stride_n + c * conv_stride_c +
                d * conv_stride_d + h * conv_stride_h + w * conv_stride_w;
            value = conv[offset];
        }
        tile[ty + j][tx] = value;
    }

    __syncthreads();

    // Transposed shared-memory access gives coalesced NCHW residual reads
    // and output writes.
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const long long s = spatial_base + tx;
        const long long c = channel_base + ty + j;

        if (n < batch && s < spatial && c < channels) {
            const long long out_offset = (n * channels + c) * spatial + s;
            const float conv_value = tile[tx][ty + j];
            out[out_offset] = epilogue_value(
                conv_value, add[out_offset], bias[c]);
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias,
    int64_t channels) {
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.dim() == 5 && add.dim() == 5,
                "conv and add must be 5D tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.sizes() == add.sizes(),
                "input shapes must match");
    TORCH_CHECK(conv.size(1) == channels && bias.numel() == channels,
                "bias size must match channels");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch = conv.size(0);
    const long long depth = conv.size(2);
    const long long height = conv.size(3);
    const long long width = conv.size(4);
    const long long spatial = depth * height * width;

    auto out = torch::empty(
        {batch, channels, depth, height, width}, conv.options());

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>((spatial + 31) / 32),
        static_cast<unsigned int>(batch));

    fused_epilogue_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        batch,
        channels,
        depth,
        height,
        width,
        conv.stride(0),
        conv.stride(1),
        conv.stride(2),
        conv.stride(3),
        conv.stride(4));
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
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
            bias=False,
        )
        self.conv_transpose.to(memory_format=torch.channels_last_3d)

        kernel_dims = (
            (kernel_size,) * 3
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        fan_in = out_channels * math.prod(kernel_dims)
        bound = 1.0 / math.sqrt(fan_in)
        self.conv_bias = nn.Parameter(torch.empty(out_channels))
        nn.init.uniform_(self.conv_bias, -bound, bound)

        # Retained for parity with the original module; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv = self.conv_transpose(x)
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_bias, conv.shape[1]
        )
