import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_epilogue_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add_input,
    torch::Tensor bias);
"""

_fused_epilogue_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float post_process(
    float conv_value, float add_value, float bias_value) {
    float z = conv_value + bias_value;
    z = z + add_value;

    float clamp_value = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
    float hardswish = z * clamp_value / 6.0f;
    return z * hardswish;
}

// Each CTA loads a 32-channel by 64-spatial tile from channels-last
// convolution output, then writes the epilogue result in NCDHW order.
__global__ void fused_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add_input,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t channels,
    int64_t spatial_size) {
    __shared__ float tile[32][65];

    const int64_t n = static_cast<int64_t>(blockIdx.z);
    const int64_t spatial_base = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t channel_base = static_cast<int64_t>(blockIdx.y) * 32;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Coalesced NHWC loads, transposed into shared memory.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int local_s = ty + i * 8;
        const int64_t s = spatial_base + local_s;
        const int64_t c = channel_base + tx;
        if (s < spatial_size && c < channels) {
            const int64_t conv_idx = (n * spatial_size + s) * channels + c;
            tile[tx][local_s] = conv[conv_idx];
        }
    }

    __syncthreads();

    const int tid = ty * 32 + tx;
    const int local_c = tid >> 3;
    const int spatial_group = tid & 7;
    const int64_t c = channel_base + local_c;
    const int64_t s0 = spatial_base + spatial_group * 8;

    if (c < channels) {
        const int64_t out_idx = (n * channels + c) * spatial_size + s0;
        const int s_local = spatial_group * 8;

        const float* add_ptr = add_input + out_idx;
        float* out_ptr = output + out_idx;

        const bool full_vector = (s0 + 7 < spatial_size);
        const bool aligned =
            ((reinterpret_cast<uintptr_t>(add_ptr) |
              reinterpret_cast<uintptr_t>(out_ptr)) & 15u) == 0;

        if (full_vector && aligned) {
            const float4 add0 = *reinterpret_cast<const float4*>(add_ptr);
            const float4 add1 = *reinterpret_cast<const float4*>(add_ptr + 4);

            const float b = bias[c];
            const float4 result0 = make_float4(
                post_process(tile[local_c][s_local + 0], add0.x, b),
                post_process(tile[local_c][s_local + 1], add0.y, b),
                post_process(tile[local_c][s_local + 2], add0.z, b),
                post_process(tile[local_c][s_local + 3], add0.w, b));
            const float4 result1 = make_float4(
                post_process(tile[local_c][s_local + 4], add1.x, b),
                post_process(tile[local_c][s_local + 5], add1.y, b),
                post_process(tile[local_c][s_local + 6], add1.z, b),
                post_process(tile[local_c][s_local + 7], add1.w, b));

            *reinterpret_cast<float4*>(out_ptr) = result0;
            *reinterpret_cast<float4*>(out_ptr + 4) = result1;
        } else {
            const float b = bias[c];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int64_t s = s0 + k;
                if (s < spatial_size) {
                    const int64_t idx = out_idx + k;
                    output[idx] = post_process(
                        tile[local_c][s_local + k],
                        add_input[idx],
                        b);
                }
            }
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add_input,
    torch::Tensor bias) {
    const int64_t batch = conv.size(0);
    const int64_t channels = conv.size(1);
    const int64_t spatial_size =
        conv.size(2) * conv.size(3) * conv.size(4);

    auto output = torch::empty(conv.sizes(), conv.options());

    const int64_t tiles_s = (spatial_size + 63) / 64;
    const int64_t tiles_c = (channels + 31) / 32;

    if (batch > 0 && tiles_s > 0 && tiles_c > 0) {
        dim3 grid(
            static_cast<unsigned int>(tiles_s),
            static_cast<unsigned int>(tiles_c),
            static_cast<unsigned int>(batch));
        dim3 block(32, 8);

        fused_epilogue_kernel<<<
            grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            add_input.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial_size);
    }

    return output;
}
"""

_fused_epilogue = load_inline(
    name="fused_channels_last_conv_epilogue_tile64",
    cpp_sources=_fused_epilogue_cpp,
    cuda_sources=_fused_epilogue_cuda,
    functions=["fused_epilogue_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_channels_last,
            self.conv_transpose.weight,
            bias=None,
            stride=self.conv_transpose.stride,
            padding=self.conv_transpose.padding,
            output_padding=self.conv_transpose.output_padding,
            groups=self.conv_transpose.groups,
            dilation=self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue_cuda(
            conv, add_input, self.conv_transpose.bias
        )
