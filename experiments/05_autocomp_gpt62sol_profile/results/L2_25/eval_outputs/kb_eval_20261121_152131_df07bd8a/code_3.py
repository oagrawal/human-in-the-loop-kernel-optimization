import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save);
"""

_CUDA = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <vector>

constexpr int kThreads = 128;

template <bool Save>
__device__ __forceinline__ void update_min(
    float value, int channel, float& best, int& winner) {
    // Strict comparison retains the first tie, including signed zeros.
    // An unordered comparison selects the first NaN and then keeps it.
    const bool take = !(value >= best) && !isnan(best);
    best = take ? value : best;
    if constexpr (Save) {
        winner = take ? channel : winner;
    }
}

template <bool Save, int StaticChannels>
__global__ __launch_bounds__(kThreads)
void reduce_vec4(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    int channels,
    int64_t plane) {
    const int64_t s = 4 * (int64_t(blockIdx.x) * kThreads + threadIdx.x);
    if (s >= plane) return;

    const int64_t dst = int64_t(blockIdx.y) * plane + s;
    const float* row = x + int64_t(blockIdx.y) * channels * plane + s;
    const int count = StaticChannels == 0 ? channels : StaticChannels;

    float4 m = make_float4(
        CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F);
    int4 w = make_int4(0, 0, 0, 0);

    #pragma unroll 4
    for (int c = 0; c < count; ++c) {
        const float4 v =
            *reinterpret_cast<const float4*>(row + int64_t(c) * plane);
        const float b = bias[c];
        update_min<Save>(__fadd_rn(v.x, b), c, m.x, w.x);
        update_min<Save>(__fadd_rn(v.y, b), c, m.y, w.y);
        update_min<Save>(__fadd_rn(v.z, b), c, m.z, w.z);
        update_min<Save>(__fadd_rn(v.w, b), c, m.w, w.w);
    }

    const float4 t = make_float4(
        tanhf(m.x), tanhf(m.y), tanhf(m.z), tanhf(m.w));
    *reinterpret_cast<float4*>(out + dst) = make_float4(
        tanhf(t.x), tanhf(t.y), tanhf(t.z), tanhf(t.w));

    if constexpr (Save) {
        *reinterpret_cast<float4*>(first + dst) = t;
        *reinterpret_cast<int4*>(winners + dst) = w;
    }
}

// Handles unaligned spatial planes and strided convolution outputs without
// materializing a contiguous copy of the convolution output.
template <bool Save>
__global__ __launch_bounds__(kThreads)
void reduce_strided(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    int channels,
    int64_t plane,
    int64_t width,
    int64_t sn, int64_t sc, int64_t sh, int64_t sw) {
    const int64_t s = int64_t(blockIdx.x) * kThreads + threadIdx.x;
    if (s >= plane) return;

    const int64_t n = blockIdx.y;
    const int64_t h = s / width;
    const int64_t col = s - h * width;
    const float* row = x + n * sn + h * sh + col * sw;

    float best = CUDART_INF_F;
    int winner = 0;
    #pragma unroll 4
    for (int c = 0; c < channels; ++c) {
        update_min<Save>(
            __fadd_rn(row[int64_t(c) * sc], bias[c]), c, best, winner);
    }

    const int64_t dst = n * plane + s;
    const float t = tanhf(best);
    out[dst] = tanhf(t);
    if constexpr (Save) {
        first[dst] = t;
        winners[dst] = winner;
    }
}

template <bool Save>
void launch_reduce(
    const at::Tensor& x,
    const at::Tensor& bias,
    at::Tensor& out,
    at::Tensor& first,
    at::Tensor& winners,
    cudaStream_t stream) {
    const int channels = static_cast<int>(x.size(1));
    const int64_t plane = x.size(2) * x.size(3);
    const float* xp = x.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* tp = Save ? first.data_ptr<float>() : nullptr;
    int* wp = Save ? winners.data_ptr<int>() : nullptr;

    const bool vectorized =
        x.is_contiguous() && plane % 4 == 0 &&
        (reinterpret_cast<std::uintptr_t>(xp) & 15) == 0;

    const int tile = vectorized ? 4 * kThreads : kThreads;
    const dim3 grid(
        static_cast<unsigned>((plane + tile - 1) / tile),
        static_cast<unsigned>(x.size(0)));

    if (vectorized) {
        if (channels == 64) {
            reduce_vec4<Save, 64><<<grid, kThreads, 0, stream>>>(
                xp, bp, op, tp, wp, channels, plane);
        } else {
            reduce_vec4<Save, 0><<<grid, kThreads, 0, stream>>>(
                xp, bp, op, tp, wp, channels, plane);
        }
    } else {
        reduce_strided<Save><<<grid, kThreads, 0, stream>>>(
            xp, bp, op, tp, wp, channels, plane, x.size(3),
            x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save) {
    TORCH_CHECK(x.is_cuda() && bias.device() == x.device(),
                "expected convolution output and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "expected FP32 convolution output and bias");
    TORCH_CHECK(x.dim() == 4 && x.size(1) > 0 &&
                bias.dim() == 1 && bias.size(0) == x.size(1),
                "expected NCHW input and one bias per channel");
    TORCH_CHECK(x.size(0) <= 65535, "batch exceeds the CUDA grid y limit");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {x.size(0), int64_t(1), x.size(2), x.size(3)};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        const auto bias_contiguous = bias.contiguous();
        if (save) {
            launch_reduce<true>(x, bias_contiguous, out, first, winners, stream.stream());
        } else {
            launch_reduce<false>(x, bias_contiguous, out, first, winners, stream.stream());
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""

_ext = load_inline(
    name="fused_conv_bias_min_double_tanh_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["bias_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class _BiasMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        out, first, winners = _ext.bias_min_tanh_cuda(x, bias, True)
        ctx.save_for_backward(out, first, winners)
        ctx.conv_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        out, first, winners = ctx.saved_tensors
        grad = torch.ops.aten.tanh_backward.default(grad_out, out)
        grad = torch.ops.aten.tanh_backward.default(grad, first)

        # torch.min(dim=...) routes the gradient to the first winning channel.
        grad_conv = grad.new_zeros(ctx.conv_shape)
        grad_conv.scatter_(1, winners.to(torch.int64), grad)
        grad_bias = (
            grad_conv.sum(dim=(0, 2, 3)) if ctx.needs_input_grad[1] else None
        )
        return grad_conv if ctx.needs_input_grad[0] else None, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        y = F.conv2d(
            x, conv.weight, None, conv.stride, conv.padding,
            conv.dilation, conv.groups,
        )
        if torch.is_grad_enabled() and (y.requires_grad or conv.bias.requires_grad):
            return _BiasMinTanh.apply(y, conv.bias)
        return _ext.bias_min_tanh_cuda(y, conv.bias, False)[0]


if __name__ == "__main__":
    # Optional correctness check and warmed-up benchmark. Extension compilation
    # happens before timing, and both paths use the same convolution parameters.
    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    with torch.inference_mode():
        expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected

        warmup, iterations = 8, 30
        for fused in (False, True):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            for i in range(warmup + iterations):
                if i == warmup:
                    start.record()
                if fused:
                    result = model(x)
                else:
                    result = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
            stop.record()
            stop.synchronize()
            print(f"{'fused' if fused else 'reference'}: "
                  f"{start.elapsed_time(stop) / iterations:.3f} ms/forward")
            del result
