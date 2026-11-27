import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_nhwc", &fused_min_tanh_nhwc);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ y,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int total)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int p = blockIdx.x * warps_per_block + warp;

    if (p >= total) {
        return;
    }

    float v = __int_as_float(0x7f800000);
    const int base = p * channels;

    if ((channels & 3) == 0) {
        const int chunks = (channels + 127) / 128;

        #pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int c = chunk * 128 + lane * 4;
            if (c + 3 < channels) {
                const float4 a = *reinterpret_cast<const float4*>(y + base + c);
                const float4 b = *reinterpret_cast<const float4*>(bias + c);
                const float m0 = fminf(a.x + b.x, a.y + b.y);
                const float m1 = fminf(a.z + b.z, a.w + b.w);
                v = fminf(v, fminf(m0, m1));
            }

            if (channels > 128 &&
                __any_sync(0xffffffffu, v <= -7.0f)) {
                break;
            }
        }
    } else {
        const int chunks = (channels + 31) / 32;

        #pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int c = chunk * 32 + lane;
            if (c < channels) {
                v = fminf(v, y[base + c] + bias[c]);
            }

            if (channels > 128 &&
                __any_sync(0xffffffffu, v <= -7.0f)) {
                break;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }

    if (lane == 0) {
        out[p] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_nhwc(torch::Tensor y, torch::Tensor bias) {
    TORCH_CHECK(y.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        y.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(
        y.dim() == 4 && bias.dim() == 1,
        "expected a 4D convolution output and 1D bias");
    TORCH_CHECK(
        y.is_contiguous(at::MemoryFormat::ChannelsLast),
        "convolution output must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(y.device());

    const int n = static_cast<int>(y.size(0));
    const int channels = static_cast<int>(y.size(1));
    const int h = static_cast<int>(y.size(2));
    const int w = static_cast<int>(y.size(3));
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int total = n * h * w;
    auto out = torch::empty({n, 1, h, w}, y.options());
    if (total == 0) {
        return out;
    }

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = (total + warps_per_block - 1) / warps_per_block;

    min_tanh_nhwc_kernel<<<
        blocks,
        threads,
        0,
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
            name="modelnew_channels_last_min_tanh_early_exit",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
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
        return self._postprocess.fused_min_tanh_nhwc(y, self.conv.bias)
