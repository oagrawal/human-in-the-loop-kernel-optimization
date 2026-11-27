import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor y, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int WARPS_PER_BLOCK = 4;

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int total)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int p = blockIdx.x * WARPS_PER_BLOCK + warp;

    if (p >= total) {
        return;
    }

    float v = INFINITY;
    const int base = p * channels;
    const int vec_channels = channels & ~3;

    // float4 loads require both the row in y and bias to be 16-byte aligned.
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(y + base) & 0xF) == 0) &&
        ((reinterpret_cast<uintptr_t>(bias) & 0xF) == 0);

    if (aligned) {
        const float4* y4 = reinterpret_cast<const float4*>(y + base);
        const float4* bias4 = reinterpret_cast<const float4*>(bias);

        // Each lane handles groups of four channels, then advances by a warp.
        for (int g = lane; g < vec_channels / 4; g += 32) {
            const float4 a = y4[g];
            const float4 b = bias4[g];
            const float m0 = fminf(a.x + b.x, a.y + b.y);
            const float m1 = fminf(a.z + b.z, a.w + b.w);
            v = fminf(v, fminf(m0, m1));
        }

        // Handle any channels left after the float4 groups.
        for (int c = vec_channels + lane; c < channels; c += 32) {
            v = fminf(v, y[base + c] + bias[c]);
        }
    } else {
        // An unaligned row cannot safely use float4 loads.
        for (int c = lane; c < channels; c += 32) {
            v = fminf(v, y[base + c] + bias[c]);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }

    if (lane == 0) {
        out[p] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(y.dim() == 4, "y must be a 4D tensor");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
                "y must use channels-last memory format");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int n = static_cast<int>(y.size(0));
    const int channels = static_cast<int>(y.size(1));
    const int h = static_cast<int>(y.size(2));
    const int w = static_cast<int>(y.size(3));
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int total = n * h * w;
    auto out = torch::empty({n, 1, h, w}, y.options());

    constexpr int threads = WARPS_PER_BLOCK * 32;
    const int blocks = (total + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    min_tanh_nhwc_kernel<<<blocks, threads, 0,
                           at::cuda::getCurrentCUDAStream().stream()>>>(
        y.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="channels_last_fused_min_tanh_vec4",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_min_tanh"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _EXTENSION


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        self._postprocess = _get_extension()

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = self.conv._conv_forward(x, self.conv.weight, None)
        return self._postprocess.fused_min_tanh(y, self.conv.bias)
