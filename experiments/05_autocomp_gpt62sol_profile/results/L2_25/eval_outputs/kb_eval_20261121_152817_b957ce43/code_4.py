import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> fused_epilogue_cuda(
    torch::Tensor z, torch::Tensor bias, bool save);
"""


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kLanesPerPixel = 16;
constexpr int kPixelsPerBlock = kThreads / kLanesPerPixel;
constexpr int kMaxBlocks = 4096;

// Keep the first channel on ties, including ties between NaNs.
template <typename T>
__device__ __forceinline__ bool take_right(T left, T right) {
    return right < left || (::isnan(right) && !::isnan(left));
}

__device__ __forceinline__ float apply_tanh(float x) {
    return ::tanhf(x);
}

__device__ __forceinline__ double apply_tanh(double x) {
    return ::tanh(x);
}

template <bool Save>
__global__ void epilogue_fp32_c64(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    float* __restrict__ y,
    float* __restrict__ first_tanh,
    uint8_t* __restrict__ indices,
    int pixels) {
    const int lane = threadIdx.x & 15;
    const unsigned mask =
        (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const int start =
        int(blockIdx.x) * kPixelsPerBlock + threadIdx.x / kLanesPerPixel;
    const int step = int(gridDim.x) * kPixelsPerBlock;

    const float4 b = reinterpret_cast<const float4*>(bias)[lane];
    const float4* __restrict__ z4 = reinterpret_cast<const float4*>(z);

    for (int p = start; p < pixels; p += step) {
        const float4 a = z4[int64_t(p) * 16 + lane];
        float v = a.x + b.x;
        int winner = lane * 4;

        const float rest[3] = {a.y + b.y, a.z + b.z, a.w + b.w};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (take_right(v, rest[j])) {
                v = rest[j];
                if constexpr (Save) {
                    winner = lane * 4 + j + 1;
                }
            }
        }

        // At each stage, the lanes that feed lane 0 combine adjacent
        // channel ranges in order, preserving the first minimum.
        #pragma unroll
        for (int delta = 1; delta < 16; delta *= 2) {
            const float other = __shfl_down_sync(mask, v, delta, 16);
            int other_winner = 0;
            if constexpr (Save) {
                other_winner = __shfl_down_sync(mask, winner, delta, 16);
            }
            if (take_right(v, other)) {
                v = other;
                if constexpr (Save) {
                    winner = other_winner;
                }
            }
        }

        if (lane == 0) {
            const float t = apply_tanh(v);
            y[p] = apply_tanh(t);
            if constexpr (Save) {
                first_tanh[p] = t;
                indices[p] = static_cast<uint8_t>(winner);
            }
        }
    }
}

// Fused CUDA implementation for other channel counts, dtypes, or alignments.
template <typename T, bool Save>
__global__ void epilogue_generic(
    const T* __restrict__ z,
    const T* __restrict__ bias,
    T* __restrict__ y,
    T* __restrict__ first_tanh,
    int64_t* __restrict__ indices,
    int64_t pixels,
    int64_t channels) {
    using A = at::opmath_type<T>;
    const int64_t start = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = int64_t(gridDim.x) * blockDim.x;

    for (int64_t p = start; p < pixels; p += step) {
        const T* row = z + p * channels;

        // Preserve the rounding that occurs between PyTorch operators
        // when the storage dtype is FP16 or BF16.
        A v = A(T(A(row[0]) + A(bias[0])));
        int64_t winner = 0;
        for (int64_t c = 1; c < channels; ++c) {
            const A other = A(T(A(row[c]) + A(bias[c])));
            if (take_right(v, other)) {
                v = other;
                if constexpr (Save) {
                    winner = c;
                }
            }
        }

        const T t = T(apply_tanh(v));
        y[p] = T(apply_tanh(A(t)));
        if constexpr (Save) {
            first_tanh[p] = t;
            indices[p] = winner;
        }
    }
}

} // namespace

std::vector<torch::Tensor> fused_epilogue_cuda(
    torch::Tensor z, torch::Tensor bias, bool save) {
    TORCH_CHECK(z.is_cuda() && bias.device() == z.device(),
                "convolution output and bias must be on the same CUDA device");
    TORCH_CHECK(
        z.dim() == 4 && z.is_contiguous(at::MemoryFormat::ChannelsLast),
        "expected a channels-last convolution output");

    const int64_t channels = z.size(1);
    TORCH_CHECK(channels > 0 && bias.dim() == 1 &&
                bias.numel() == channels && bias.is_contiguous() &&
                bias.scalar_type() == z.scalar_type(), "invalid bias");

    const c10::cuda::CUDAGuard guard(z.device());
    auto y = torch::empty({z.size(0), 1, z.size(2), z.size(3)}, z.options());
    const int64_t pixels = y.numel();
    const bool fast =
        z.scalar_type() == at::kFloat && channels == 64 &&
        pixels <= std::numeric_limits<int>::max() -
                      kMaxBlocks * kPixelsPerBlock &&
        ((reinterpret_cast<std::uintptr_t>(z.data_ptr()) |
          reinterpret_cast<std::uintptr_t>(bias.data_ptr())) & 15u) == 0;

    torch::Tensor t;
    torch::Tensor idx;
    if (save) {
        t = torch::empty_like(y);
        idx = torch::empty(
            y.sizes(), z.options().dtype(fast ? at::kByte : at::kLong));
    }

    if (pixels != 0) {
        const auto stream =
            c10::cuda::getCurrentCUDAStream(z.get_device()).stream();

        if (fast) {
            const int blocks = static_cast<int>(std::min<int64_t>(
                kMaxBlocks, 1 + (pixels - 1) / kPixelsPerBlock));
            if (save) {
                epilogue_fp32_c64<true><<<blocks, kThreads, 0, stream>>>(
                    z.data_ptr<float>(), bias.data_ptr<float>(),
                    y.data_ptr<float>(), t.data_ptr<float>(),
                    idx.data_ptr<uint8_t>(), static_cast<int>(pixels));
            } else {
                epilogue_fp32_c64<false><<<blocks, kThreads, 0, stream>>>(
                    z.data_ptr<float>(), bias.data_ptr<float>(),
                    y.data_ptr<float>(), nullptr, nullptr,
                    static_cast<int>(pixels));
            }
        } else {
            const int blocks = static_cast<int>(std::min<int64_t>(
                kMaxBlocks, 1 + (pixels - 1) / kThreads));
            AT_DISPATCH_FLOATING_TYPES_AND2(
                at::ScalarType::Half, at::ScalarType::BFloat16,
                z.scalar_type(), "fused_epilogue_generic", [&] {
                    if (save) {
                        epilogue_generic<scalar_t, true>
                            <<<blocks, kThreads, 0, stream>>>(
                                z.data_ptr<scalar_t>(), bias.data_ptr<scalar_t>(),
                                y.data_ptr<scalar_t>(), t.data_ptr<scalar_t>(),
                                idx.data_ptr<int64_t>(), pixels, channels);
                    } else {
                        epilogue_generic<scalar_t, false>
                            <<<blocks, kThreads, 0, stream>>>(
                                z.data_ptr<scalar_t>(), bias.data_ptr<scalar_t>(),
                                y.data_ptr<scalar_t>(), nullptr, nullptr,
                                pixels, channels);
                    }
                });
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save) {
        return {y, t, idx};
    }
    return {y};
}
"""


_EXT = load_inline(
    name="conv_bias_min_tanh2_a100",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_epilogue_cuda"],
    extra_cflags=["-O3", "-std=c++17"],
    extra_cuda_cflags=["-O3", "-std=c++17"],
    with_cuda=True,
)


class _Epilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bias):
        y, first_tanh, indices = _EXT.fused_epilogue_cuda(z, bias, True)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(y, first_tanh, indices)
        ctx.z_shape = z.shape
        # Return the intermediate as an auxiliary output so it has an
        # autograd edge when differentiating through backward.
        return y, first_tanh

    @staticmethod
    def backward(ctx, grad_y, grad_first_tanh):
        y, first_tanh, indices = ctx.saved_tensors
        tanh_backward = torch.ops.aten.tanh_backward.default

        grad_t = grad_first_tanh
        if grad_y is not None:
            from_y = tanh_backward(grad_y, y)
            grad_t = from_y if grad_t is None else from_y + grad_t
        if grad_t is None:
            return None, None

        grad_min = tanh_backward(grad_t, first_tanh)
        grad_z = torch.empty(
            ctx.z_shape,
            dtype=grad_min.dtype,
            device=grad_min.device,
            memory_format=torch.channels_last,
        ).zero_()
        grad_z.scatter_(1, indices.long(), grad_min)

        grad_bias = grad_z.sum((0, 2, 3)) if ctx.needs_input_grad[1] else None
        return grad_z if ctx.needs_input_grad[0] else None, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        unbatched = x.ndim == 3
        if unbatched:
            x = x.unsqueeze(0)

        x = x.contiguous(memory_format=torch.channels_last)
        z = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        ).contiguous(memory_format=torch.channels_last)

        bias = self.conv.bias.to(dtype=z.dtype).contiguous()
        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            y, _ = _Epilogue.apply(z, bias)
        else:
            y, = _EXT.fused_epilogue_cuda(z, bias, False)

        return y.squeeze(0) if unbatched else y
