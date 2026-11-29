import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_add_hardswish_mul_cuda(
    torch::Tensor conv_output,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size);
"""

_fused_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int TILE_SIZE = 32;
constexpr int BLOCK_ROWS = 8;

// Swizzle rows in shared memory while preserving 16-byte alignment for
// four-float vectors.
__device__ __forceinline__ int shared_index(int row, int col) {
    return row * 64 + (row >> 2) * 4 + col;
}

__device__ __forceinline__ void cp_async_16(
    float* shared_dst, const float* global_src) {
    const unsigned int shared_addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(shared_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :
        : "r"(shared_addr), "l"(global_src)
        : "memory");
}

__device__ __forceinline__ float fused_value(
    float conv, float bias, float residual) {
    const float z = (conv + bias) + residual;
    const float clamp_value = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
    const float h = z * clamp_value / 6.0f;
    return z * h;
}

__global__ void fused_add_hardswish_mul_async_kernel(
    const float* __restrict__ conv_output,
    const float* __restrict__ add_input,
    const float* __restrict__ conv_bias,
    float* __restrict__ output,
    int64_t channels,
    int64_t spatial_size,
    bool residual_vector_aligned) {
    __shared__ float tile[TILE_SIZE * 64];

    const int linear_tid = threadIdx.y * TILE_SIZE + threadIdx.x;
    const int64_t spatial_base =
        static_cast<int64_t>(blockIdx.x) * TILE_SIZE;
    const int64_t channel_base =
        static_cast<int64_t>(blockIdx.y) * TILE_SIZE;
    const int64_t batch = blockIdx.z;

    // Stage residual data from channel-major storage. Complete aligned
    // vectors use cp.async; boundaries and unaligned inputs use scalar loads.
    const int load_channel_local = linear_tid >> 3;
    const int spatial_vector = linear_tid & 7;
    const int64_t load_channel = channel_base + load_channel_local;
    const int64_t load_spatial = spatial_base + spatial_vector * 4;
    const int local_spatial = spatial_vector * 4;

    if (load_channel < channels) {
        const int64_t input_base =
            batch * channels * spatial_size + load_channel * spatial_size;

        if (residual_vector_aligned && load_spatial + 3 < spatial_size) {
            float* dst = tile + shared_index(load_channel_local, local_spatial);
            const float* src = add_input + input_base + load_spatial;
            cp_async_16(dst, src);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = local_spatial + k;
                tile[shared_index(load_channel_local, col)] =
                    (load_spatial + k < spatial_size)
                    ? add_input[input_base + load_spatial + k]
                    : 0.0f;
            }
        }
    }

    asm volatile("cp.async.commit_group;\n" ::: "memory");

    // Load convolution and bias values while residual copies are in flight.
    const int channel_group = linear_tid & 7;
    const int output_spatial_local = linear_tid >> 3;
    const int64_t spatial = spatial_base + output_spatial_local;
    const int64_t channel = channel_base + channel_group * 4;

    float4 conv = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 bias = make_float4(0.f, 0.f, 0.f, 0.f);
    int64_t output_offset = 0;
    bool output_vector_aligned = false;

    if (spatial < spatial_size && channel < channels) {
        output_offset =
            (batch * spatial_size + spatial) * channels + channel;

        if (channel + 3 < channels) {
            const float* conv_ptr = conv_output + output_offset;
            const float* bias_ptr = conv_bias + channel;
            float* out_ptr = output + output_offset;

            output_vector_aligned =
                ((reinterpret_cast<uintptr_t>(conv_ptr) |
                  reinterpret_cast<uintptr_t>(bias_ptr) |
                  reinterpret_cast<uintptr_t>(out_ptr)) & 0xF) == 0;

            if (output_vector_aligned) {
                conv = *reinterpret_cast<const float4*>(conv_ptr);
                bias = *reinterpret_cast<const float4*>(bias_ptr);
            } else {
                conv.x = conv_output[output_offset + 0];
                conv.y = conv_output[output_offset + 1];
                conv.z = conv_output[output_offset + 2];
                conv.w = conv_output[output_offset + 3];

                bias.x = conv_bias[channel + 0];
                bias.y = conv_bias[channel + 1];
                bias.z = conv_bias[channel + 2];
                bias.w = conv_bias[channel + 3];
            }
        } else {
            conv.x = conv_output[output_offset + 0];
            bias.x = conv_bias[channel + 0];

            if (channel + 1 < channels) {
                conv.y = conv_output[output_offset + 1];
                bias.y = conv_bias[channel + 1];
            }
            if (channel + 2 < channels) {
                conv.z = conv_output[output_offset + 2];
                bias.z = conv_bias[channel + 2];
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    if (spatial < spatial_size && channel < channels) {
        const int row0 = channel_group * 4 + 0;
        const int row1 = channel_group * 4 + 1;
        const int row2 = channel_group * 4 + 2;
        const int row3 = channel_group * 4 + 3;

        if (channel + 3 < channels && output_vector_aligned) {
            const float4 result = make_float4(
                fused_value(
                    conv.x, bias.x,
                    tile[shared_index(row0, output_spatial_local)]),
                fused_value(
                    conv.y, bias.y,
                    tile[shared_index(row1, output_spatial_local)]),
                fused_value(
                    conv.z, bias.z,
                    tile[shared_index(row2, output_spatial_local)]),
                fused_value(
                    conv.w, bias.w,
                    tile[shared_index(row3, output_spatial_local)]));

            *reinterpret_cast<float4*>(output + output_offset) = result;
        } else {
            output[output_offset + 0] = fused_value(
                conv.x, bias.x,
                tile[shared_index(row0, output_spatial_local)]);

            if (channel + 1 < channels) {
                output[output_offset + 1] = fused_value(
                    conv.y, bias.y,
                    tile[shared_index(row1, output_spatial_local)]);
            }
            if (channel + 2 < channels) {
                output[output_offset + 2] = fused_value(
                    conv.z, bias.z,
                    tile[shared_index(row2, output_spatial_local)]);
            }
            if (channel + 3 < channels) {
                output[output_offset + 3] = fused_value(
                    conv.w, bias.w,
                    tile[shared_index(row3, output_spatial_local)]);
            }
        }
    }
}

torch::Tensor fused_add_hardswish_mul_cuda(
    torch::Tensor conv_output,
    torch::Tensor add_input,
    torch::Tensor conv_bias,
    int64_t channels,
    int64_t spatial_size) {
    const int64_t numel = conv_output.numel();
    auto output = torch::empty(
        conv_output.sizes(),
        conv_output.options().memory_format(at::MemoryFormat::ChannelsLast3d));

    if (numel == 0) {
        return output;
    }

    const int64_t batch_size = conv_output.size(0);
    const bool residual_vector_aligned =
        (spatial_size % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(add_input.data_ptr<float>()) & 0xF) == 0);

    const dim3 threads(TILE_SIZE, BLOCK_ROWS);
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + TILE_SIZE - 1) / TILE_SIZE),
        static_cast<unsigned int>((channels + TILE_SIZE - 1) / TILE_SIZE),
        static_cast<unsigned int>(batch_size));

    fused_add_hardswish_mul_async_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_output.data_ptr<float>(),
        add_input.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size,
        residual_vector_aligned);

    return output;
}
"""

_fused_ops = load_inline(
    name="fused_add_hardswish_mul_async_swizzle_ext",
    cpp_sources=_fused_cpp_source,
    cuda_sources=_fused_cuda_source,
    functions=["fused_add_hardswish_mul_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """3D transposed convolution with an async-staged fused epilogue."""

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
            bias=True,
        )
        self.conv_transpose.to(memory_format=torch.channels_last_3d)

        self.conv_bias = self.conv_transpose.bias
        self.conv_transpose.bias = None

        # Retained for compatibility with the original model; unused in forward.
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        conv_output = self.conv_transpose(x)

        channels = conv_output.size(1)
        spatial_size = (
            conv_output.size(2) * conv_output.size(3) * conv_output.size(4)
        )

        return _fused_ops.fused_add_hardswish_mul_cuda(
            conv_output,
            add_input,
            self.conv_bias,
            channels,
            spatial_size,
        )
