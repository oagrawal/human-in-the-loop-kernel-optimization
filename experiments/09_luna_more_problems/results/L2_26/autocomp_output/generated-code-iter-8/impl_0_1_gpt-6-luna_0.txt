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

__device__ __forceinline__ float4 load4_cg(const float* p) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ void store4_cs(float* p, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
}

__device__ __forceinline__ float apply_epilogue(
    float conv_value,
    float add_value,
    float bias_value)
{
    float y = (conv_value + bias_value) + add_value;
    float h = y * fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
    return y * (h * (1.0f / 6.0f));
}

__global__ void vectorized_epilogue_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ add,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long channels,
    long long spatial_size)
{
    __shared__ float tile[32][33];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const long long batch = blockIdx.z;
    const long long spatial_base = (long long)blockIdx.x * 32;
    const long long channel_base = (long long)blockIdx.y * 32;

    // Load coalesced NHWC data, staging it for the NCHW output traversal.
    const int load_s = warp * 4 + (lane >> 3);
    const int load_c = (lane & 7) * 4;
    const long long s = spatial_base + load_s;
    const long long c = channel_base + load_c;

    if (s < spatial_size && c < channels) {
        const long long input_offset =
            (batch * spatial_size + s) * channels + c;

        if ((channels & 3LL) == 0 && c + 3 < channels) {
            const float4 v = load4_cg(conv + input_offset);
            tile[load_s][load_c + 0] = v.x;
            tile[load_s][load_c + 1] = v.y;
            tile[load_s][load_c + 2] = v.z;
            tile[load_s][load_c + 3] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (c + k < channels) {
                    tile[load_s][load_c + k] = conv[input_offset + k];
                }
            }
        }
    }

    __syncthreads();

    // Traverse add/output contiguously in NCHW order.
    const int store_c = warp * 4 + (lane >> 3);
    const int store_s = (lane & 7) * 4;
    const long long out_c = channel_base + store_c;
    const long long out_s = spatial_base + store_s;

    if (out_c < channels && out_s < spatial_size) {
        const long long output_offset =
            (batch * channels + out_c) * spatial_size + out_s;
        const float b = bias[out_c];

        if ((spatial_size & 3LL) == 0 && out_s + 3 < spatial_size) {
            const float4 a = load4_cg(add + output_offset);
            float4 result;
            result.x = apply_epilogue(tile[store_s + 0][store_c], a.x, b);
            result.y = apply_epilogue(tile[store_s + 1][store_c], a.y, b);
            result.z = apply_epilogue(tile[store_s + 2][store_c], a.z, b);
            result.w = apply_epilogue(tile[store_s + 3][store_c], a.w, b);
            store4_cs(out + output_offset, result);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long long current_s = out_s + k;
                if (current_s < spatial_size) {
                    const long long offset = output_offset + k;
                    out[offset] = apply_epilogue(
                        tile[store_s + k][store_c],
                        add[offset],
                        b);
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

    const dim3 threads(256);
    const dim3 blocks(
        static_cast<unsigned int>((spatial_size + 31) / 32),
        static_cast<unsigned int>((channels + 31) / 32),
        static_cast<unsigned int>(batch_size));

    vectorized_epilogue_kernel<<<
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
    name="conv_transpose3d_streaming_epilogue",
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
