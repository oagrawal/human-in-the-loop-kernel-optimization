import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>

torch::Tensor pack_channels_last(const torch::Tensor& x);
torch::Tensor channels_last_bias_min_tanh(
    const torch::Tensor& x, const torch::Tensor& bias);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>

// Transpose a [C, H*W] matrix per batch. The padding eliminates
// shared-memory bank conflicts on transposed reads.
template <typename Index, bool FullTiles>
__global__ void nchw_to_nhwc_tiled(
    const float* __restrict__ src, float* __restrict__ dst,
    Index spatial, Index channels, Index spatial_tiles,
    Index tiles_per_batch, Index total_tiles) {
    __shared__ float tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    for (Index id = blockIdx.x; id < total_tiles; id += gridDim.x) {
        const Index n = id / tiles_per_batch;
        const Index local = id - n * tiles_per_batch;
        const Index ct = local / spatial_tiles;
        const Index st = local - ct * spatial_tiles;
        const Index c0 = ct * 32;
        const Index s0 = st * 32;
        const Index base = n * channels * spatial;

        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const Index c = c0 + ty + j;
            const Index s = s0 + tx;
            if (FullTiles || (c < channels && s < spatial))
                tile[ty + j][tx] = src[base + c * spatial + s];
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const Index s = s0 + ty + j;
            const Index c = c0 + tx;
            if (FullTiles || (s < spatial && c < channels))
                dst[base + s * channels + c] = tile[tx][ty + j];
        }

        if (id + gridDim.x < total_tiles)
            __syncthreads();
    }
}

// Direct gather for strided inputs and small channel counts, where
// a 32-channel shared-memory tile would leave most lanes idle.
__global__ void pack_strided(
    const float* __restrict__ src, float* __restrict__ dst,
    int64_t count, int64_t channels, int64_t height, int64_t width,
    int64_t sn, int64_t sc, int64_t sh, int64_t sw) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t p = i / channels;
        const int64_t c = i - p * channels;
        const int64_t row = p / width;
        const int64_t w = p - row * width;
        const int64_t n = row / height;
        const int64_t h = row - n * height;
        dst[i] = src[n * sn + c * sc + h * sh + w * sw];
    }
}

template <typename Index>
static void launch_transpose(
    const float* src, float* dst, int64_t spatial, int64_t channels,
    int64_t n, cudaStream_t stream) {
    const int64_t sx = (spatial + 31) / 32;
    const int64_t per_batch = sx * ((channels + 31) / 32);
    const int64_t total = n * per_batch;
    const int blocks = static_cast<int>(std::min<int64_t>(total, 65535));
    const dim3 threads(32, 8);
    if (spatial % 32 == 0 && channels % 32 == 0) {
        nchw_to_nhwc_tiled<Index, true><<<blocks, threads, 0, stream>>>(
            src, dst, spatial, channels, sx, per_batch, total);
    } else {
        nchw_to_nhwc_tiled<Index, false><<<blocks, threads, 0, stream>>>(
            src, dst, spatial, channels, sx, per_batch, total);
    }
}

torch::Tensor pack_channels_last(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.scalar_type() == at::kFloat,
                "Expected a 4D CUDA FP32 input");
    if (x.is_contiguous(at::MemoryFormat::ChannelsLast))
        return x;

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty(
        x.sizes(), x.options().memory_format(at::MemoryFormat::ChannelsLast));
    const int64_t count = x.numel();
    if (count == 0) return out;

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const auto* src = x.data_ptr<float>();
    auto* dst = out.data_ptr<float>();
    const int64_t channels = x.size(1);
    const int64_t spatial = x.size(2) * x.size(3);
    if (x.is_contiguous() && channels >= 16 && spatial >= 16) {
        if (count <= (int64_t(1) << 30)) {
            launch_transpose<unsigned>(
                src, dst, spatial, channels, x.size(0), stream);
        } else {
            launch_transpose<int64_t>(
                src, dst, spatial, channels, x.size(0), stream);
        }
    } else {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            std::min<int64_t>((count - 1) / threads + 1, 65535));
        pack_strided<<<blocks, threads, 0, stream>>>(
            src, dst, count, channels, x.size(2), x.size(3),
            x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__device__ __forceinline__ float finish(float m, bool nan) {
    return nan ? CUDART_NAN_F : tanhf(tanhf(m));
}

__global__ void reduce64(
    const float* __restrict__ x, const float* __restrict__ bias,
    float* __restrict__ out, int64_t pixels) {
    const int lane = threadIdx.x & 31;
    const int sublane = lane & 15;
    const int64_t first = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 4);
    const int64_t step = int64_t(gridDim.x) * 8;
    const unsigned mask = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    const float4 b = reinterpret_cast<const float4*>(bias)[sublane];

    for (int64_t p = first; p < pixels; p += step) {
        const float4 v = reinterpret_cast<const float4*>(x)[p * 16 + sublane];
        const float a0 = v.x + b.x;
        const float a1 = v.y + b.y;
        const float a2 = v.z + b.z;
        const float a3 = v.w + b.w;
        const bool any_nan = __any_sync(
            mask, isnan(a0) | isnan(a1) | isnan(a2) | isnan(a3));
        float m = fminf(fminf(a0, a1), fminf(a2, a3));
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            m = fminf(m, __shfl_down_sync(mask, m, offset, 16));
        if (sublane == 0) out[p] = finish(m, any_nan);
    }
}

__global__ void reduce_generic(
    const float* __restrict__ x, const float* __restrict__ bias,
    float* __restrict__ out, int64_t pixels, int64_t channels) {
    const int lane = threadIdx.x & 31;
    const int64_t first = int64_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t step = int64_t(gridDim.x) * 4;

    for (int64_t p = first; p < pixels; p += step) {
        const float* row = x + p * channels;
        float m = CUDART_INF_F;
        bool nan = false;
        for (int64_t c = lane; c < channels; c += 32) {
            const float v = row[c] + bias[c];
            nan |= isnan(v);
            m = fminf(m, v);
        }
        const bool any_nan = __any_sync(0xffffffffu, nan);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            m = fminf(m, __shfl_down_sync(0xffffffffu, m, offset));
        if (lane == 0) out[p] = finish(m, any_nan);
    }
}

torch::Tensor channels_last_bias_min_tanh(
    const torch::Tensor& x, const torch::Tensor& bias) {
    TORCH_CHECK(x.is_cuda() && bias.device() == x.device(),
                "Expected input and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "Expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "Expected a channels-last convolution result");
    const int64_t channels = x.size(1);
    TORCH_CHECK(channels > 0 && bias.dim() == 1 && bias.is_contiguous() &&
                bias.numel() == channels, "Invalid convolution bias");

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty({x.size(0), 1, x.size(2), x.size(3)}, x.options());
    const int64_t pixels = out.numel();
    if (pixels == 0) return out;

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const auto* xp = x.data_ptr<float>();
    const auto* bp = bias.data_ptr<float>();
    auto* op = out.data_ptr<float>();
    const bool vectorized = channels == 64 &&
        ((reinterpret_cast<std::uintptr_t>(xp) |
          reinterpret_cast<std::uintptr_t>(bp)) & 15u) == 0;
    const int groups = vectorized ? 8 : 4;
    const int blocks = static_cast<int>(
        std::min<int64_t>((pixels - 1) / groups + 1, 65535));

    if (vectorized)
        reduce64<<<blocks, 128, 0, stream>>>(xp, bp, op, pixels);
    else
        reduce_generic<<<blocks, 128, 0, stream>>>(xp, bp, op, pixels, channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="fp32_tiled_pack_bias_min_tanh",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["pack_channels_last", "channels_last_bias_min_tanh"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).to(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        conv = self.conv
        y = F.conv2d(
            _ext.pack_channels_last(x),
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        y = y.contiguous(memory_format=torch.channels_last)
        return _ext.channels_last_bias_min_tanh(y, conv.bias)
