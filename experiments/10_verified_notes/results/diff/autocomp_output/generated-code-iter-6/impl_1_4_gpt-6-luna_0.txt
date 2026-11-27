import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nhwc(torch::Tensor x, torch::Tensor bias);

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
#include <cfloat>
#include <cstdint>

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t total)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t p =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (p >= total) return;

    const float* x_row = x + p * channels;
    float v = FLT_MAX;

    // Advance to a channel index at which both rows are float4-aligned.
    const uint64_t x_addr = reinterpret_cast<uint64_t>(x_row);
    const uint64_t bias_addr = reinterpret_cast<uint64_t>(bias);
    const int prefix = static_cast<int>(((16 - (x_addr & 15)) & 15) / sizeof(float));
    const bool aligned =
        prefix < channels &&
        (((bias_addr + static_cast<uint64_t>(prefix) * sizeof(float)) & 15) == 0);

    if (aligned) {
        // Scalar channels before the first aligned float4.
        for (int c = lane; c < prefix; c += 32) {
            v = fminf(v, x_row[c] + bias[c]);
        }

        const int vector_count = (channels - prefix) / 4;
        for (int group = lane; group < vector_count; group += 32) {
            const int c = prefix + group * 4;
            const float4 xv = *reinterpret_cast<const float4*>(x_row + c);
            const float4 bv = *reinterpret_cast<const float4*>(bias + c);
            float local_min = fminf(xv.x + bv.x, xv.y + bv.y);
            local_min = fminf(local_min, xv.z + bv.z);
            local_min = fminf(local_min, xv.w + bv.w);
            v = fminf(v, local_min);
        }

        // Scalar channels after the last complete float4.
        const int tail_start = prefix + vector_count * 4;
        for (int c = tail_start + lane; c < channels; c += 32) {
            v = fminf(v, x_row[c] + bias[c]);
        }
    } else {
        // The row cannot be safely vector-loaded; process it scalarly.
        for (int c = lane; c < channels; c += 32) {
            v = fminf(v, x_row[c] + bias[c]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }

    if (lane == 0) {
        out[p] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_nhwc(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be a 4D tensor");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "convolution output must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int64_t total = static_cast<int64_t>(n) * h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    min_tanh_nhwc_kernel<<<blocks, threads, 0,
                           at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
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
            name="modelnew_channels_last_min_tanh_vec4",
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
