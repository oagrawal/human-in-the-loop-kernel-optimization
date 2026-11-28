import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_post_nhwc(torch::Tensor x, torch::Tensor bias);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ void update_min(
    float value, float* local_min, int* local_nan) {
    if (isnan(value)) {
        *local_nan = 1;
    } else if (value < *local_min) {
        *local_min = value;
    }
}

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t channels) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t output_idx =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    if (output_idx >= total) return;

    const int64_t row_base = output_idx * channels;
    float local_min = INFINITY;
    int local_nan = 0;

    // Scalar prologue aligns x[row_base + head] for float4 loads.
    int head = static_cast<int>((4 - (row_base & 3)) & 3);
    if (head > channels) head = static_cast<int>(channels);

    for (int c = lane; c < head; c += 32) {
        update_min(x[row_base + c] + bias[c], &local_min, &local_nan);
    }

    const int64_t vector_groups = (channels - head) / 4;
    for (int64_t group = lane; group < vector_groups; group += 32) {
        const int64_t c = head + group * 4;
        const float4 xv =
            *reinterpret_cast<const float4*>(x + row_base + c);

        update_min(xv.x + bias[c + 0], &local_min, &local_nan);
        update_min(xv.y + bias[c + 1], &local_min, &local_nan);
        update_min(xv.z + bias[c + 2], &local_min, &local_nan);
        update_min(xv.w + bias[c + 3], &local_min, &local_nan);
    }

    const int64_t tail_start = head + vector_groups * 4;
    for (int64_t c = tail_start + lane; c < channels; c += 32) {
        update_min(x[row_base + c] + bias[c], &local_min, &local_nan);
    }

    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);
        if (other_min < local_min) local_min = other_min;
        local_nan |= other_nan;
    }

    if (lane == 0) {
        const float min_value = local_nan ? nanf("") : local_min;
        out[output_idx] = tanhf(tanhf(min_value));
    }
}

torch::Tensor fused_post_nhwc(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 4 && bias.dim() == 1, "invalid input dimensions");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t n = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    TORCH_CHECK(bias.size(0) == channels, "bias size must match channels");

    c10::cuda::CUDAGuard device_guard(x.device());
    auto out = torch::empty({n, 1, h, w}, x.options());

    const int64_t total = n * h * w;
    if (total == 0) return out;

    constexpr int threads = 128;
    constexpr int outputs_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + outputs_per_block - 1) / outputs_per_block);

    fused_post_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_FUSED_EXT = None


def _get_fused_extension():
    global _FUSED_EXT
    if _FUSED_EXT is None:
        _FUSED_EXT = load_inline(
            name="fused_bias_min_tanh_nhwc_vec4_ext",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fused_post_nhwc"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _FUSED_EXT


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        conv = self.conv
        x = x.contiguous(memory_format=torch.channels_last)

        y = F.conv2d(
            x,
            conv.weight,
            None,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        y = y.contiguous(memory_format=torch.channels_last)

        return _get_fused_extension().fused_post_nhwc(y, conv.bias)
