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

__global__ void min_tanh_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t total_positions)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t position =
        static_cast<int64_t>(blockIdx.x) * 4 + warp;

    if (position >= total_positions) {
        return;
    }

    // The convolution output is contiguous in NHWC order.
    const int64_t base = position * channels;
    float value = CUDART_INF_F;

    for (int c = lane; c < channels; c += 32) {
        value = fminf(value, x[base + c] + bias[c]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, value, offset);
        value = fminf(value, other);
    }

    if (lane == 0) {
        out[position] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_min_tanh_nhwc(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
        "inputs must be float32");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "convolution output must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t total_positions = n * h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());
    if (total_positions == 0) {
        return out;
    }

    constexpr int threads = 128;  // Four warps, each processing one position.
    const int blocks = static_cast<int>((total_positions + 3) / 4);

    min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_EXTENSION = None


def _get_extension():
    global _EXTENSION
    if _EXTENSION is None:
        _EXTENSION = load_inline(
            name="modelnew_channels_last_min_tanh",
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

        self._postprocess = _get_extension()

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        y = self.conv._conv_forward(x, self.conv.weight, None)
        y = y.contiguous(memory_format=torch.channels_last)
        return self._postprocess.fused_min_tanh_nhwc(y, self.conv.bias)
