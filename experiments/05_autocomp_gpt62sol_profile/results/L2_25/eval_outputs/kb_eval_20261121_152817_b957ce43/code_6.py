import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> bias_min_tanh2_cuda(
    const at::Tensor& z, const at::Tensor& bias, bool save);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &bias_min_tanh2_cuda);
}
"""


_CUDA = r"""
#include <ATen/ATen.h>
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
constexpr int kLanes = 8;
constexpr int kPixelsPerBlock = kThreads / kLanes;
constexpr int kMaxBlocks = 4096;

// The left operand represents earlier channels. Preserve it on ties,
// including signed zeros and pairs of NaNs. A NaN beats any number.
template <bool Save>
__device__ __forceinline__ void merge_min(
    float right, int right_index, float& left, int& left_index) {
    const bool take_right = !(left <= right) && !isnan(left);
    left = take_right ? right : left;
    if constexpr (Save) {
        left_index = take_right ? right_index : left_index;
    }
}

template <bool Save>
__device__ __forceinline__ float biased_min4(
    float4 v, float4 b, int c, int& index) {
    float left = v.x + b.x;
    float right = v.z + b.z;
    int li = c;
    int ri = c + 2;
    merge_min<Save>(v.y + b.y, c + 1, left, li);
    merge_min<Save>(v.w + b.w, c + 3, right, ri);
    merge_min<Save>(right, ri, left, li);
    if constexpr (Save) {
        index = li;
    }
    return left;
}

template <bool Save, typename Index>
__device__ __forceinline__ void store_pixel(
    Index pixel, float value, int winner, float* out,
    float* first_tanh, int32_t* indices) {
    const float t = tanhf(value);
    out[pixel] = tanhf(t);
    if constexpr (Save) {
        first_tanh[pixel] = t;
        indices[pixel] = winner;
    }
}

template <bool Save, bool FullBlocks>
__global__ void post64(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    int pixels,
    float* __restrict__ out,
    float* __restrict__ first_tanh,
    int32_t* __restrict__ indices) {
    const int lane = threadIdx.x & (kLanes - 1);
    const int group = threadIdx.x / kLanes;
    const int c = lane * 8;
    const int v = lane * 2;
    const auto* z4 = reinterpret_cast<const float4*>(z);
    const auto* b4 = reinterpret_cast<const float4*>(bias);
    const float4 b0 = b4[v];
    const float4 b1 = b4[v + 1];

    const int step = gridDim.x * kPixelsPerBlock;
    for (int base = blockIdx.x * kPixelsPerBlock; base < pixels; base += step) {
        const int pixel = base + group;
        const bool valid = FullBlocks || pixel < pixels;
        float best = 0.0f;
        int winner = c;

        if (valid) {
            const int offset = 16 * pixel + v;
            const float4 a0 = z4[offset];
            const float4 a1 = z4[offset + 1];
            int other_index = c + 4;
            best = biased_min4<Save>(a0, b0, c, winner);
            const float other =
                biased_min4<Save>(a1, b1, c + 4, other_index);
            merge_min<Save>(other, other_index, best, winner);
        }

        // Distances 1, 2, 4 merge adjacent ranges in channel order.
        // All lanes participate, even in the final partial block.
        #pragma unroll
        for (int delta = 1; delta < kLanes; delta <<= 1) {
            const float other =
                __shfl_down_sync(0xffffffffu, best, delta, kLanes);
            int other_index = 0;
            if constexpr (Save) {
                other_index = __shfl_down_sync(
                    0xffffffffu, winner, delta, kLanes);
            }
            merge_min<Save>(other, other_index, best, winner);
        }

        if (lane == 0 && valid) {
            store_pixel<Save>(pixel, best, winner, out, first_tanh, indices);
        }
    }
}

template <bool Save>
__global__ void post_generic(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    int channels,
    int64_t pixels,
    float* __restrict__ out,
    float* __restrict__ first_tanh,
    int32_t* __restrict__ indices) {
    const int64_t step = int64_t(gridDim.x) * blockDim.x;
    for (int64_t pixel = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         pixel < pixels; pixel += step) {
        const float* row = z + pixel * channels;
        float best = row[0] + bias[0];
        int winner = 0;
        for (int c = 1; c < channels; ++c) {
            merge_min<Save>(row[c] + bias[c], c, best, winner);
        }
        store_pixel<Save>(pixel, best, winner, out, first_tanh, indices);
    }
}

template <bool Save>
void launch_post(
    const float* z, const float* bias, int channels, int64_t pixels,
    float* out, float* first_tanh, int32_t* indices, cudaStream_t stream) {
    const auto address_bits =
        reinterpret_cast<uintptr_t>(z) | reinterpret_cast<uintptr_t>(bias);
    const bool vectorized = channels == 64 && (address_bits & 15u) == 0 &&
        pixels <= std::numeric_limits<int>::max() / 16;
    const int work = vectorized ? kPixelsPerBlock : kThreads;
    const int blocks = static_cast<int>(
        std::min<int64_t>(kMaxBlocks, (pixels - 1) / work + 1));

    if (!vectorized) {
        post_generic<Save><<<blocks, kThreads, 0, stream>>>(
            z, bias, channels, pixels, out, first_tanh, indices);
    } else if (pixels % kPixelsPerBlock == 0) {
        post64<Save, true><<<blocks, kThreads, 0, stream>>>(
            z, bias, static_cast<int>(pixels), out, first_tanh, indices);
    } else {
        post64<Save, false><<<blocks, kThreads, 0, stream>>>(
            z, bias, static_cast<int>(pixels), out, first_tanh, indices);
    }
}

}  // namespace

std::vector<at::Tensor> bias_min_tanh2_cuda(
    const at::Tensor& z, const at::Tensor& bias, bool save) {
    TORCH_CHECK(z.is_cuda() && z.device() == bias.device(),
                "expected tensors on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat,
                "expected float32 tensors");
    TORCH_CHECK(z.dim() == 4 &&
                z.is_contiguous(at::MemoryFormat::ChannelsLast),
                "expected channels-last convolution output");
    TORCH_CHECK(z.size(1) > 0 &&
                z.size(1) <= std::numeric_limits<int32_t>::max() &&
                bias.dim() == 1 && bias.numel() == z.size(1) &&
                bias.is_contiguous(),
                "invalid bias or channel count");

    const c10::cuda::CUDAGuard guard(z.device());
    auto out = at::empty({z.size(0), 1, z.size(2), z.size(3)}, z.options());
    at::Tensor first_tanh;
    at::Tensor indices;
    if (save) {
        first_tanh = at::empty_like(out);
        indices = at::empty(out.sizes(), z.options().dtype(at::kInt));
    }

    const int64_t pixels = out.numel();
    if (pixels != 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream(z.get_device());
        const int channels = static_cast<int>(z.size(1));
        if (save) {
            launch_post<true>(
                z.data_ptr<float>(), bias.data_ptr<float>(), channels, pixels,
                out.data_ptr<float>(), first_tanh.data_ptr<float>(),
                indices.data_ptr<int32_t>(), stream.stream());
        } else {
            launch_post<false>(
                z.data_ptr<float>(), bias.data_ptr<float>(), channels, pixels,
                out.data_ptr<float>(), nullptr, nullptr, stream.stream());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return save ? std::vector<at::Tensor>{out, first_tanh, indices}
                : std::vector<at::Tensor>{out};
}
"""


_EXT = load_inline(
    name="conv_bias_min_tanh2_nhwc_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    extra_cflags=["-O3", "-std=c++17"],
    extra_cuda_cflags=["-O3", "-std=c++17"],
    with_cuda=True,
    verbose=False,
)


class _FusedPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bias):
        y, first_tanh, indices = _EXT.forward(z, bias, True)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(y, first_tanh, indices)
        ctx.conv_shape = z.shape
        # Keep this intermediate connected for higher-order gradients.
        return y, first_tanh

    @staticmethod
    def backward(ctx, grad_y, grad_first):
        if grad_y is None and grad_first is None:
            return None, None

        y, first_tanh, indices = ctx.saved_tensors
        tanh_backward = torch.ops.aten.tanh_backward.default
        if grad_y is not None:
            g = tanh_backward(grad_y, y)
            if grad_first is not None:
                g = g + grad_first
        else:
            g = grad_first
        g = tanh_backward(g, first_tanh)

        dense = torch.empty(
            ctx.conv_shape,
            device=g.device,
            dtype=g.dtype,
            memory_format=torch.channels_last,
        ).zero_()
        dense.scatter_(1, indices.long(), g)

        grad_z = dense if ctx.needs_input_grad[0] else None
        grad_bias = dense.sum((0, 2, 3)) if ctx.needs_input_grad[1] else None
        return grad_z, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        z = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        z = z.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias.contiguous()

        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            y, _ = _FusedPost.apply(z, bias)
            return y
        return _EXT.forward(z, bias, False)[0]
