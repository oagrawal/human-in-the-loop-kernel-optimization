import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> fused_epilogue(
    const at::Tensor& z, const at::Tensor& bias, bool save_aux);
"""


_CUDA = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kLanes = 8;
constexpr int kPixelsPerBlock = kThreads / kLanes;
constexpr unsigned kWarpMask = 0xffffffffu;

__device__ __forceinline__ float nan_min(float a, float b) {
    // Unlike fminf, this propagates a NaN from either operand.
    float result;
    asm("min.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float min4(float4 a) {
    return nan_min(nan_min(a.x, a.y), nan_min(a.z, a.w));
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ bool matches_min(float a, float best) {
    return a == best || (isnan(a) && isnan(best));
}

template <bool Save>
__device__ __forceinline__ void merge(
    float value, int index, float& best, int& best_index) {
    if constexpr (Save) {
        const bool value_nan = isnan(value);
        const bool best_nan = isnan(best);
        const bool take = value_nan
            ? (!best_nan || index < best_index)
            : (!best_nan &&
               (value < best || (value == best && index < best_index)));
        if (take) {
            best = value;
            best_index = index;
        }
    } else {
        best = nan_min(best, value);
    }
}

template <bool Save>
__device__ __forceinline__ void write_result(
    int64_t pixel, float best, int index,
    float* y, float* first_tanh, int* argmin) {
    const float t = tanhf(best);
    y[pixel] = tanhf(t);
    if constexpr (Save) {
        first_tanh[pixel] = t;
        argmin[pixel] = index;
    }
}

template <bool Save, bool Vec64>
__global__ void epilogue_kernel(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    float* __restrict__ y,
    float* __restrict__ first_tanh,
    int* __restrict__ argmin,
    int64_t pixels,
    int channels) {
    const int lane = threadIdx.x & (kLanes - 1);
    const int group = threadIdx.x / kLanes;

    float4 bias_lo, bias_hi;
    if constexpr (Vec64) {
        const auto* bias4 = reinterpret_cast<const float4*>(bias);
        bias_lo = bias4[lane];
        bias_hi = bias4[lane + kLanes];
    }

    const int64_t step = static_cast<int64_t>(gridDim.x) * kPixelsPerBlock;
    for (int64_t base = static_cast<int64_t>(blockIdx.x) * kPixelsPerBlock;
         base < pixels; base += step) {
        const int64_t pixel = base + group;
        const bool valid = pixel < pixels;

        if constexpr (Vec64) {
            // Each subgroup reads two contiguous 128-byte spans per pixel.
            float4 lo = make_float4(
                CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F);
            float4 hi = lo;
            if (valid) {
                const auto* row4 = reinterpret_cast<const float4*>(z) + pixel * 16;
                lo = add4(row4[lane], bias_lo);
                hi = add4(row4[lane + kLanes], bias_hi);
            }
            const float lo_min = min4(lo);
            const float hi_min = min4(hi);
            float best = nan_min(lo_min, hi_min);

            if constexpr (Save) {
                // Reduce just the values, then identify the first matching
                // float4 with two ballots. This avoids shuffling indices.
                #pragma unroll
                for (int d = kLanes / 2; d > 0; d /= 2) {
                    best = nan_min(best, __shfl_xor_sync(kWarpMask, best, d, kLanes));
                }
                const int shift = (threadIdx.x & 31) & ~(kLanes - 1);
                const unsigned lo_matches =
                    (__ballot_sync(kWarpMask, matches_min(lo_min, best)) >> shift)
                    & 0xffu;
                const unsigned hi_matches =
                    (__ballot_sync(kWarpMask, matches_min(hi_min, best)) >> shift)
                    & 0xffu;
                const int chunk = __ffs(lo_matches | (hi_matches << kLanes)) - 1;
                if (valid && (chunk & (kLanes - 1)) == lane) {
                    const float4 v = chunk < kLanes ? lo : hi;
                    const int offset = matches_min(v.x, best) ? 0
                                     : matches_min(v.y, best) ? 1
                                     : matches_min(v.z, best) ? 2 : 3;
                    const float winner = offset == 0 ? v.x : offset == 1 ? v.y
                                       : offset == 2 ? v.z : v.w;
                    write_result<true>(
                        pixel, winner, 4 * chunk + offset, y, first_tanh, argmin);
                }
            } else {
                #pragma unroll
                for (int d = kLanes / 2; d > 0; d /= 2) {
                    best = nan_min(best, __shfl_down_sync(kWarpMask, best, d, kLanes));
                }
                if (valid && lane == 0) {
                    write_result<false>(pixel, best, 0, y, nullptr, nullptr);
                }
            }
        } else {
            float best = CUDART_INF_F;
            int best_index = INT_MAX;
            if (valid) {
                const float* row = z + pixel * channels;
                for (int64_t c = lane; c < channels; c += kLanes) {
                    merge<Save>(row[c] + bias[c], static_cast<int>(c),
                                best, best_index);
                }
            }
            #pragma unroll
            for (int d = kLanes / 2; d > 0; d /= 2) {
                const float other = __shfl_down_sync(kWarpMask, best, d, kLanes);
                int other_index = 0;
                if constexpr (Save) {
                    other_index =
                        __shfl_down_sync(kWarpMask, best_index, d, kLanes);
                }
                merge<Save>(other, other_index, best, best_index);
            }
            if (valid && lane == 0) {
                write_result<Save>(
                    pixel, best, best_index, y, first_tanh, argmin);
            }
        }
    }
}

template <bool Save>
void launch(
    bool vec64, int blocks, cudaStream_t stream,
    const float* z, const float* bias, float* y,
    float* first_tanh, int* argmin, int64_t pixels, int channels) {
    if (vec64) {
        epilogue_kernel<Save, true><<<blocks, kThreads, 0, stream>>>(
            z, bias, y, first_tanh, argmin, pixels, channels);
    } else {
        epilogue_kernel<Save, false><<<blocks, kThreads, 0, stream>>>(
            z, bias, y, first_tanh, argmin, pixels, channels);
    }
}

}  // namespace

std::vector<at::Tensor> fused_epilogue(
    const at::Tensor& z, const at::Tensor& bias, bool save_aux) {
    TORCH_CHECK(z.is_cuda() && bias.device() == z.device(),
                "expected CUDA tensors on the same device");
    TORCH_CHECK(z.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "expected FP32 tensors");
    TORCH_CHECK(z.dim() == 4 && z.is_contiguous(at::MemoryFormat::ChannelsLast),
                "expected channels-last convolution output");
    TORCH_CHECK(z.size(1) > 0 && z.size(1) <= INT_MAX &&
                bias.dim() == 1 && bias.numel() == z.size(1) &&
                bias.is_contiguous(), "invalid bias or channel count");

    const c10::cuda::CUDAGuard guard(z.device());
    auto y = at::empty({z.size(0), 1, z.size(2), z.size(3)}, z.options());
    at::Tensor t, argmin;
    if (save_aux) {
        t = at::empty_like(y);
        argmin = at::empty(y.sizes(), y.options().dtype(at::kInt));
    }

    const int64_t pixels = y.numel();
    if (pixels > 0) {
        const int channels = static_cast<int>(z.size(1));
        const float* zp = z.data_ptr<float>();
        const float* bp = bias.data_ptr<float>();
        const bool vec64 = channels == 64 &&
            reinterpret_cast<std::uintptr_t>(zp) % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(bp) % 16 == 0;
        const int blocks = static_cast<int>(
            std::min<int64_t>((pixels - 1) / kPixelsPerBlock + 1, 8192));
        const auto stream = c10::cuda::getCurrentCUDAStream(z.get_device());

        if (save_aux) {
            launch<true>(vec64, blocks, stream.stream(), zp, bp, y.data_ptr<float>(),
                         t.data_ptr<float>(), argmin.data_ptr<int>(), pixels, channels);
        } else {
            launch<false>(vec64, blocks, stream.stream(), zp, bp, y.data_ptr<float>(),
                          nullptr, nullptr, pixels, channels);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save_aux) {
        return {y, t, argmin};
    }
    return {y};
}
"""


@functools.lru_cache(maxsize=1)
def _extension():
    return load_inline(
        name="modelnew_cl_conv_min_tanh_epilogue",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["fused_epilogue"],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


class _Epilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bias):
        y, t, argmin = _extension().fused_epilogue(z, bias, True)
        ctx.z_shape = z.shape
        ctx.save_for_backward(t, y, argmin)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        t, y, argmin = ctx.saved_tensors
        n, c, h, w = ctx.z_shape
        grad_min = (grad_y * (1.0 - y.square())) * (1.0 - t.square())

        # torch.min(dim=1) sends the whole gradient to the first winner.
        grad_rows = grad_min.new_zeros((n * h * w, c))
        grad_rows.scatter_(
            1, argmin.reshape(-1, 1).long(), grad_min.reshape(-1, 1)
        )

        grad_z = None
        if ctx.needs_input_grad[0]:
            grad_z = grad_rows.view(n, h, w, c).permute(0, 3, 1, 2)
        grad_bias = grad_rows.sum(dim=0) if ctx.needs_input_grad[1] else None
        return grad_z, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        conv = self.conv
        x = x.contiguous(memory_format=torch.channels_last)
        z = F.conv2d(
            x, conv.weight, None, conv.stride, conv.padding,
            conv.dilation, conv.groups,
        )
        z = z.contiguous(memory_format=torch.channels_last)
        bias = conv.bias.contiguous()

        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            return _Epilogue.apply(z, bias)
        return _extension().fused_epilogue(z, bias, False)[0]
