import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postprocess_cpp = r"""
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void reduce_and_store(
    float2 r,
    float2 b,
    int lane,
    int64_t pixel,
    float* __restrict__ out) {
    float local_min = fminf(r.x + b.x, r.y + b.y);

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, local_min, offset);
        local_min = fminf(local_min, other);
    }

    if (lane == 0) {
        out[pixel] = tanhf(tanhf(local_min));
    }
}

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_pixels) {
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int PIXELS_PER_WARP = 16;
    constexpr int CHANNEL_PAIRS = 32;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t block_base =
        static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK * PIXELS_PER_WARP;

    const float2* __restrict__ raw_pairs =
        reinterpret_cast<const float2*>(raw);
    const float2* __restrict__ bias_pairs =
        reinterpret_cast<const float2*>(bias);

    const float2 b = bias_pairs[lane];

    #pragma unroll
    for (int iter = 0; iter < PIXELS_PER_WARP; iter += 4) {
        const int64_t p0 =
            block_base + static_cast<int64_t>(warp) * PIXELS_PER_WARP + iter;
        const int64_t p1 = p0 + 1;
        const int64_t p2 = p0 + 2;
        const int64_t p3 = p0 + 3;

        float2 r0, r1, r2, r3;

        // Issue the four independent pixel loads before doing the reductions.
        if (p0 < total_pixels) {
            r0 = raw_pairs[p0 * CHANNEL_PAIRS + lane];
        }
        if (p1 < total_pixels) {
            r1 = raw_pairs[p1 * CHANNEL_PAIRS + lane];
        }
        if (p2 < total_pixels) {
            r2 = raw_pairs[p2 * CHANNEL_PAIRS + lane];
        }
        if (p3 < total_pixels) {
            r3 = raw_pairs[p3 * CHANNEL_PAIRS + lane];
        }

        if (p0 < total_pixels) {
            reduce_and_store(r0, b, lane, p0, out);
        }
        if (p1 < total_pixels) {
            reduce_and_store(r1, b, lane, p1, out);
        }
        if (p2 < total_pixels) {
            reduce_and_store(r2, b, lane, p2, out);
        }
        if (p3 < total_pixels) {
            reduce_and_store(r3, b, lane, p3, out);
        }
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t total_pixels = batch * height * width;

    auto out = torch::empty({batch, 1, height, width}, raw.options());

    constexpr int threads = 256;
    constexpr int pixels_per_block = 8 * 16;
    const int blocks = static_cast<int>(
        (total_pixels + pixels_per_block - 1) / pixels_per_block);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_channels_last_min_tanh_unroll4",
    cpp_sources=_fused_postprocess_cpp,
    cuda_sources=_fused_postprocess_cuda,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)

        raw = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_postprocess.fused_postprocess_cuda(raw, self.conv.bias)
