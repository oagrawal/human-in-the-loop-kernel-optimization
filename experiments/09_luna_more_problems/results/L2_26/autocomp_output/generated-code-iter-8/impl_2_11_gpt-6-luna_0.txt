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

__device__ __forceinline__ float apply_epilogue(
    float conv_value,
    float add_value,
    float bias_value)
{
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

// Stage a channels-last convolution tile, then write contiguous N,C,S
// output rows. Each row peels up to three scalars so its interior can use
// aligned float4 loads and stores.
__global__ void tiled_vectorized_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_size)
{
    __shared__ float tile[128][33];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const long long batch = blockIdx.z;
    const long long spatial_base = (long long)blockIdx.x * 128;
    const long long channel_base = (long long)blockIdx.y * 32;

    // Load the channels-last convolution tile, coalesced across channels.
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const long long local_s = ty + (long long)j * 8;
        const long long s = spatial_base + local_s;
        const long long c = channel_base + tx;
        if (s < spatial_size && c < channels) {
            const long long input_offset =
                (batch * spatial_size + s) * channels + c;
            tile[local_s][tx] = conv[input_offset];
        }
    }

    __syncthreads();

    const long long remaining = spatial_size - spatial_base;
    const int valid = remaining >= 128 ? 128 : (int)remaining;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long c = channel_base + ty + (long long)j * 8;
        if (c < channels) {
            const int local_c = ty + j * 8;
            const long long row_offset = (batch * channels + c) * spatial_size;

            // Both add and out have aligned allocation bases. Choose the
            // first spatial position whose row address is 16-byte aligned.
            const uintptr_t row_addr =
                reinterpret_cast<uintptr_t>(add + row_offset + spatial_base);
            const int raw_peel = (int)(((16u - (row_addr & 15u)) & 15u) >> 2);
            const int peel = raw_peel < valid ? raw_peel : valid;
            const int vector_count = (valid - peel) / 4;

            // Scalar prefix before the aligned vectorized interior.
            if (tx == 0) {
                const float b = bias[c];
                for (int k = 0; k < peel; ++k) {
                    const long long offset = row_offset + spatial_base + k;
                    out[offset] = apply_epilogue(
                        tile[k][local_c], add[offset], b);
                }
            }

            // Warp lanes handle adjacent four-element runs in the output row.
            if (tx < vector_count) {
                const int local_s = peel + tx * 4;
                const long long offset = row_offset + spatial_base + local_s;
                const float4 add_v =
                    *reinterpret_cast<const float4*>(add + offset);
                float4 out_v;
                const float b = bias[c];

                out_v.x = apply_epilogue(tile[local_s + 0][local_c], add_v.x, b);
                out_v.y = apply_epilogue(tile[local_s + 1][local_c], add_v.y, b);
                out_v.z = apply_epilogue(tile[local_s + 2][local_c], add_v.z, b);
                out_v.w = apply_epilogue(tile[local_s + 3][local_c], add_v.w, b);

                *reinterpret_cast<float4*>(out + offset) = out_v;
            }

            // Scalar tail for the part of this tile not covered by float4s.
            if (tx == 31) {
                const int tail_start = peel + vector_count * 4;
                const float b = bias[c];
                for (int k = tail_start; k < valid; ++k) {
                    const long long offset = row_offset + spatial_base + k;
                    out[offset] = apply_epilogue(
                        tile[k][local_c], add[offset], b);
                }
            }
        }
    }
}

torch::Tensor fused_epilogue_cuda(
    torch::Tensor conv,
    torch::Tensor add,
    torch::Tensor bias)
{
    TORCH_CHECK(conv.is_cuda() && add.is_cuda() && bias.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == at::kFloat &&
                add.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(add.is_contiguous() && bias.is_contiguous(),
                "add and bias must be contiguous");
    TORCH_CHECK(conv.is_contiguous(at::MemoryFormat::ChannelsLast3d),
                "convolution output must be channels_last_3d");
    TORCH_CHECK(conv.sizes() == add.sizes(), "input shapes must match");
    TORCH_CHECK(conv.dim() == 5, "conv output must be 5D");
    TORCH_CHECK(bias.numel() == conv.size(1),
                "bias size must match output channels");
    TORCH_CHECK(conv.device() == add.device() &&
                conv.device() == bias.device(),
                "inputs must be on the same device");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const long long batch_size = conv.size(0);
    const long long channels = conv.size(1);
    const long long spatial_size =
        conv.size(2) * conv.size(3) * conv.size(4);

    auto out = torch::empty_like(conv, torch::MemoryFormat::Contiguous);
    if (out.numel() == 0) {
        return out;
    }

    const dim3 threads(32, 8);
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + 127) / 128),
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>(batch_size));

    tiled_vectorized_epilogue_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        add.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        spatial_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_epilogue = load_inline(
    name="conv_transpose3d_aligned_vector_epilogue",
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
        x_channels_last = x.contiguous(memory_format=torch.channels_last_3d)
        conv = F.conv_transpose3d(
            x_channels_last,
            self.conv_transpose.weight,
            None,
            self.conv_transpose.stride,
            self.conv_transpose.padding,
            self.conv_transpose.output_padding,
            self.conv_transpose.groups,
            self.conv_transpose.dilation,
        )
        return _fused_epilogue.fused_epilogue(
            conv, add_input, self.conv_transpose.bias
        )
