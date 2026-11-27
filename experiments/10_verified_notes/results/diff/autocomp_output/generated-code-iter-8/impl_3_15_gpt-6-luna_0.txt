import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_nhwc_redux(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh_nhwc_redux", &fused_min_tanh_nhwc_redux);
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

// Transform IEEE float bit patterns into unsigned keys that preserve numeric
// ordering, so an unsigned integer minimum computes the float minimum.
__device__ __forceinline__ unsigned int float_to_ordered_key(float value) {
    const unsigned int bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_key_to_float(unsigned int key) {
    const unsigned int bits =
        (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
    return __uint_as_float(bits);
}

__global__ void min_tanh_nhwc_redux_kernel(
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

    // This condition is uniform across each warp.
    if (p >= total) {
        return;
    }

    float v = FLT_MAX;

    if ((channels & 3) == 0) {
        const int vector_count = channels >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + p * channels);
        const float4* b4 = reinterpret_cast<const float4*>(bias);

        for (int i = lane; i < vector_count; i += 32) {
            const float4 xv = x4[i];
            const float4 bv = b4[i];
            v = fminf(v, xv.x + bv.x);
            v = fminf(v, xv.y + bv.y);
            v = fminf(v, xv.z + bv.z);
            v = fminf(v, xv.w + bv.w);
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            v = fminf(v, x[p * channels + c] + bias[c]);
        }
    }

    const unsigned int key = float_to_ordered_key(v);
    const unsigned int min_key = __reduce_min_sync(0xffffffffu, key);

    if (lane == 0) {
        const float min_value = ordered_key_to_float(min_key);
        out[p] = tanhf(tanhf(min_value));
    }
}

torch::Tensor fused_min_tanh_nhwc_redux(torch::Tensor x, torch::Tensor bias) {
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

    min_tanh_nhwc_redux_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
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
            name="modelnew_channels_last_min_tanh_redux",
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
        return self._postprocess.fused_min_tanh_nhwc_redux(y, self.conv.bias)
