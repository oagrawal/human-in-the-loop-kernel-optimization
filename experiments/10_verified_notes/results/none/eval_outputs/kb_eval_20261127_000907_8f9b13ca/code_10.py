import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>
#include <cstdint>

__global__ void bias_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK + warp;

    if (pixel >= total) {
        return;
    }

    float value = FLT_MAX;
    const long long base = pixel * channels;
    const float* pixel_conv = conv + base;

    // float4 loads require both channel pointers to be 16-byte aligned.
    // If the per-pixel offset prevents alignment, use the scalar path.
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(pixel_conv) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    if (aligned) {
        const int vector_channels = channels & ~3;

        // Each lane handles four adjacent channels per vector load.
        for (int c = lane * 4; c < vector_channels; c += 128) {
            const float4 cv =
                *reinterpret_cast<const float4*>(pixel_conv + c);
            const float4 bv =
                *reinterpret_cast<const float4*>(bias + c);

            float local_min = fminf(cv.x + bv.x, cv.y + bv.y);
            local_min = fminf(local_min, cv.z + bv.z);
            local_min = fminf(local_min, cv.w + bv.w);
            value = fminf(value, local_min);
        }

        // Handle up to three remaining channels.
        for (int c = vector_channels + lane; c < channels; c += 32) {
            value = fminf(value, pixel_conv[c] + bias[c]);
        }
    } else {
        // The convolution row can be unaligned when channels is not a
        // multiple of four, so use scalar loads for this pixel.
        for (int c = lane; c < channels; c += 32) {
            value = fminf(value, pixel_conv[c] + bias[c]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fminf(value, __shfl_down_sync(0xffffffff, value, offset));
    }

    if (lane == 0) {
        out[pixel] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must be four-dimensional");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    bias_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_vec4_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
