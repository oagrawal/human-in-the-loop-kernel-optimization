import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nhwc_cuda(torch::Tensor x, torch::Tensor bias);

torch::Tensor fused_min_tanh_nhwc(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "x must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(
        bias.dim() == 1 && bias.size(0) == x.size(1),
        "bias must have shape [C]");
    return fused_min_tanh_nhwc_cuda(x, bias);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float min_propagate_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return a < b ? a : b;
}

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t total) {

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    float local_min = CUDART_INF_F;
    if (pixel < total) {
        const int64_t base = pixel * channels;
        for (int c = lane; c < channels; c += 32) {
            local_min = min_propagate_nan(local_min, x[base + c] + bias[c]);
        }
    }

    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        local_min = min_propagate_nan(local_min, other);
    }

    if (lane == 0 && pixel < total) {
        out[pixel] = tanhf(tanhf(local_min));
    }
}

torch::Tensor fused_min_tanh_nhwc_cuda(torch::Tensor x, torch::Tensor bias) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int c = static_cast<int>(x.size(1));
    const int h = static_cast<int>(x.size(2));
    const int w = static_cast<int>(x.size(3));
    const int64_t total = static_cast<int64_t>(n) * h * w;

    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    fused_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        c,
        total);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ext = None


def _get_fused_ext():
    global _fused_ext
    if _fused_ext is None:
        _fused_ext = load_inline(
            name="fused_min_tanh_nhwc_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_min_tanh_nhwc"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _fused_ext


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        self._fused = _get_fused_ext()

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
        y = y.contiguous(memory_format=torch.channels_last)
        return self._fused.fused_min_tanh_nhwc(y, self.conv.bias)
