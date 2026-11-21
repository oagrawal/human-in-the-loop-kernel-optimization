import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& z, const at::Tensor& bias, bool save_aux);
"""


_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr unsigned kFullWarp = 0xffffffffu;

// Order floats using signed integer keys so Ampere can reduce them in hardware.
// torch.min propagates NaNs and selects the first channel on ties.
__device__ __forceinline__ int min_key(float x) {
    const unsigned magnitude = __float_as_uint(x) & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return INT_MIN;
    if (magnitude == 0) return 0;  // -0 and +0 compare equal.
    const int bits = __float_as_int(x);
    return bits < 0 ? (bits ^ INT_MAX) : bits;
}

template <bool Vector64, bool SaveAux>
__global__ void bias_min_tanh_kernel(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    float* __restrict__ y,
    float* __restrict__ first_tanh,
    int32_t* __restrict__ indices,
    int64_t pixels,
    int channels) {

    const int lane = threadIdx.x & 31;
    const int64_t first_pixel =
        static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int64_t step = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    // In the 64-channel case, each lane reuses its bias pair for every pixel.
    float2 bias_pair;
    if constexpr (Vector64) {
        bias_pair = reinterpret_cast<const float2*>(bias)[lane];
    }

    for (int64_t p = first_pixel; p < pixels; p += step) {
        int key;
        int channel;
        float value;

        if constexpr (Vector64) {
            // One warp reads the entire contiguous NHWC pixel in vector loads.
            const float2 a = reinterpret_cast<const float2*>(z + p * 64)[lane];
            const float v0 = a.x + bias_pair.x;
            const float v1 = a.y + bias_pair.y;
            const int k0 = min_key(v0);
            const int k1 = min_key(v1);
            const bool take_second = k1 < k0;
            key = take_second ? k1 : k0;
            channel = 2 * lane + static_cast<int>(take_second);
            value = take_second ? v1 : v0;
        } else {
            key = INT_MAX;
            channel = INT_MAX;
            value = 0.0f;
            const float* row = z + p * channels;
            for (int c = lane; c < channels; c += 32) {
                const float v = row[c] + bias[c];
                const int k = min_key(v);
                if (k < key) {
                    key = k;
                    channel = c;
                    value = v;
                }
            }
        }

        const int best_key = __reduce_min_sync(kFullWarp, key);
        const int winner = __reduce_min_sync(
            kFullWarp, key == best_key ? channel : INT_MAX);

        if (channel == winner) {
            const float t = tanhf(value);
            y[p] = tanhf(t);
            if constexpr (SaveAux) {
                first_tanh[p] = t;
                indices[p] = winner;
            }
        }
    }
}

template <bool SaveAux>
void launch_epilogue(
    const float* z, const float* bias, float* y, float* t, int32_t* indices,
    int64_t pixels, int channels, int blocks, cudaStream_t stream) {

    const bool vector64 = channels == 64 &&
        (reinterpret_cast<uintptr_t>(z) % alignof(float2) == 0) &&
        (reinterpret_cast<uintptr_t>(bias) % alignof(float2) == 0);

    if (vector64) {
        bias_min_tanh_kernel<true, SaveAux><<<blocks, kThreads, 0, stream>>>(
            z, bias, y, t, indices, pixels, channels);
    } else {
        bias_min_tanh_kernel<false, SaveAux><<<blocks, kThreads, 0, stream>>>(
            z, bias, y, t, indices, pixels, channels);
    }
}

}  // namespace

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& z, const at::Tensor& bias, bool save_aux) {

    TORCH_CHECK(z.is_cuda() && bias.device() == z.device(),
                "expected convolution output and bias on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected float32");
    TORCH_CHECK(z.dim() == 4 &&
                z.is_contiguous(at::MemoryFormat::ChannelsLast),
                "expected a channels-last convolution output");
    TORCH_CHECK(bias.dim() == 1 && bias.is_contiguous() &&
                bias.numel() == z.size(1), "expected a contiguous channel bias");
    TORCH_CHECK(z.size(1) > 0 && z.size(1) <= INT_MAX - 32,
                "unsupported channel count");

    const c10::cuda::CUDAGuard guard(z.device());
    const int channels = static_cast<int>(z.size(1));
    const int64_t pixels = z.numel() / channels;
    const std::vector<int64_t> shape{z.size(0), 1, z.size(2), z.size(3)};

    auto y = at::empty(shape, z.options());
    at::Tensor t, indices;
    if (save_aux) {
        t = at::empty(shape, z.options());
        indices = at::empty(shape, z.options().dtype(at::kInt));
    }

    if (pixels != 0) {
        const int blocks = static_cast<int>(std::min<int64_t>(
            (pixels + kWarpsPerBlock - 1) / kWarpsPerBlock, 8192));
        const auto stream = c10::cuda::getCurrentCUDAStream(z.get_device());
        const auto* z_ptr = z.data_ptr<float>();
        const auto* b_ptr = bias.data_ptr<float>();
        auto* y_ptr = y.data_ptr<float>();

        if (save_aux) {
            launch_epilogue<true>(
                z_ptr, b_ptr, y_ptr, t.data_ptr<float>(), indices.data_ptr<int32_t>(),
                pixels, channels, blocks, stream.stream());
        } else {
            launch_epilogue<false>(
                z_ptr, b_ptr, y_ptr, nullptr, nullptr,
                pixels, channels, blocks, stream.stream());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save_aux) return {y, t, indices};
    return {y};
}
"""


_EPILOGUE = load_inline(
    name="a100_fused_bias_min_double_tanh",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["bias_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80"],
    with_cuda=True,
    verbose=False,
)


class _BiasMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bias):
        y, t, indices = _EPILOGUE.bias_min_tanh_cuda(z, bias, True)
        ctx.save_for_backward(y, t, indices)
        ctx.z_shape = z.shape
        ctx.set_materialize_grads(False)
        # Returning t as an auxiliary output preserves its autograd history
        # for higher-order differentiation.
        return y, t

    @staticmethod
    def backward(ctx, grad_y, grad_t):
        y, t, indices = ctx.saved_tensors
        if grad_y is not None:
            outer_grad = grad_y * (1 - y.square())
            grad_t = outer_grad if grad_t is None else grad_t + outer_grad
        if grad_t is None:
            return None, None

        grad_min = grad_t * (1 - t.square())
        grad_z = torch.empty(
            ctx.z_shape,
            device=grad_min.device,
            dtype=grad_min.dtype,
            memory_format=torch.channels_last,
        ).zero_()
        grad_z.scatter_(1, indices.to(torch.long), grad_min)

        grad_bias = grad_z.sum(dim=(0, 2, 3)) if ctx.needs_input_grad[1] else None
        return grad_z if ctx.needs_input_grad[0] else None, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        z = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        # cuDNN already returns channels-last for the target configuration.
        # This is a no-op there and handles ambiguous layouts on other shapes.
        z = z.contiguous(memory_format=torch.channels_last)
        bias = self.conv.bias

        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            y, _ = _BiasMinTanh.apply(z, bias)
            return y
        return _EPILOGUE.bias_min_tanh_cuda(z, bias, False)[0]
