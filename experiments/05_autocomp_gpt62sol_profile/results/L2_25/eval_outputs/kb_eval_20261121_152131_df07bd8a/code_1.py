import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> bias_min_tanh2_forward(
    const at::Tensor& x, const at::Tensor& bias, bool save);

std::vector<at::Tensor> bias_min_tanh2_backward(
    const at::Tensor& grad, const at::Tensor& inner, const at::Tensor& out,
    const at::Tensor& winner, int64_t channels, bool need_x, bool need_bias);
"""


_CUDA = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int kForwardThreads = 128;
constexpr int kBackwardThreads = 256;
constexpr int kHistChannels = 64;
constexpr int kBiasShards = 256;

// Replace the current minimum if v is smaller or is the first NaN.
// In particular, equal values (including opposite signed zeros) do not replace it.
template <bool Save>
__device__ __forceinline__ void update_min(
    float v, int c, float& minimum, int& winner) {
    if constexpr (Save) {
        asm(
            "{ .reg .pred p;\n\t"
            "  setp.ltu.f32 p, %2, %0;\n\t"
            "  setp.num.and.f32 p, %0, %0, p;\n\t"
            "  selp.f32 %0, %2, %0, p;\n\t"
            "  selp.b32 %1, %3, %1, p;\n\t"
            "}"
            : "+f"(minimum), "+r"(winner)
            : "f"(v), "r"(c));
    } else {
        asm(
            "{ .reg .pred p;\n\t"
            "  setp.ltu.f32 p, %1, %0;\n\t"
            "  setp.num.and.f32 p, %0, %0, p;\n\t"
            "  selp.f32 %0, %1, %0, p;\n\t"
            "}"
            : "+f"(minimum)
            : "f"(v));
    }
}

template <bool Save, bool Vec4, int FixedChannels>
__global__ void bias_min_tanh2_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ inner,
    int* __restrict__ winner,
    int channels, int plane, int tiles_per_image) {
    const int tile = static_cast<int>(blockIdx.x);
    const int batch = tile / tiles_per_image;
    const int spatial_tile = tile - batch * tiles_per_image;
    constexpr int kPositions = Vec4 ? 4 : 1;
    const int s = (spatial_tile * kForwardThreads + threadIdx.x) * kPositions;
    if (s >= plane) {
        return;
    }

    const int nc = FixedChannels == 0 ? channels : FixedChannels;
    const int64_t base = static_cast<int64_t>(batch) * plane;
    const float* src = x + base * nc + s;
    const int64_t dst = base + s;

    float m0 = CUDART_INF_F, m1 = CUDART_INF_F;
    float m2 = CUDART_INF_F, m3 = CUDART_INF_F;
    int w0 = 0, w1 = 0, w2 = 0, w3 = 0;

    #pragma unroll 4
    for (int c = 0; c < nc; ++c) {
        const float b = bias[c];
        const float* p = src + static_cast<int64_t>(c) * plane;
        if constexpr (Vec4) {
            const float4 v = *reinterpret_cast<const float4*>(p);
            update_min<Save>(__fadd_rn(v.x, b), c, m0, w0);
            update_min<Save>(__fadd_rn(v.y, b), c, m1, w1);
            update_min<Save>(__fadd_rn(v.z, b), c, m2, w2);
            update_min<Save>(__fadd_rn(v.w, b), c, m3, w3);
        } else {
            update_min<Save>(__fadd_rn(*p, b), c, m0, w0);
        }
    }

    const float a0 = tanhf(m0);
    if constexpr (Vec4) {
        const float a1 = tanhf(m1);
        const float a2 = tanhf(m2);
        const float a3 = tanhf(m3);
        *reinterpret_cast<float4*>(out + dst) =
            make_float4(tanhf(a0), tanhf(a1), tanhf(a2), tanhf(a3));
        if constexpr (Save) {
            *reinterpret_cast<float4*>(inner + dst) = make_float4(a0, a1, a2, a3);
            *reinterpret_cast<int4*>(winner + dst) = make_int4(w0, w1, w2, w3);
        }
    } else {
        out[dst] = tanhf(a0);
        if constexpr (Save) {
            inner[dst] = a0;
            winner[dst] = w0;
        }
    }
}

template <bool Save, bool Vec4>
void launch_forward(
    const float* x, const float* bias, float* out, float* inner, int* winner,
    int64_t batch, int channels, int plane, cudaStream_t stream) {
    constexpr int kTileSize = kForwardThreads * (Vec4 ? 4 : 1);
    const int tiles = (plane + kTileSize - 1) / kTileSize;
    const int64_t blocks = batch * tiles;
    TORCH_CHECK(blocks <= INT_MAX, "forward CUDA grid is too large");
    if (channels == 64) {
        bias_min_tanh2_kernel<Save, Vec4, 64>
            <<<static_cast<unsigned>(blocks), kForwardThreads, 0, stream>>>(
                x, bias, out, inner, winner, channels, plane, tiles);
    } else {
        bias_min_tanh2_kernel<Save, Vec4, 0>
            <<<static_cast<unsigned>(blocks), kForwardThreads, 0, stream>>>(
                x, bias, out, inner, winner, channels, plane, tiles);
    }
}

// BiasMode: 0 = not requested; 1 = warp-private shared histograms;
// 2 = sharded global histograms for channel counts greater than 64.
template <int BiasMode>
__global__ void bias_min_tanh2_backward_kernel(
    const float* __restrict__ grad,
    const float* __restrict__ inner,
    const float* __restrict__ out,
    const int* __restrict__ winner,
    float* __restrict__ grad_x,
    float* __restrict__ partial_bias,
    int channels, int plane, int tiles_per_image) {
    constexpr int kWarps = kBackwardThreads / 32;
    __shared__ float hist[BiasMode == 1 ? kWarps * kHistChannels : 1];

    const int tid = threadIdx.x;
    const int tile = static_cast<int>(blockIdx.x);
    const int batch = tile / tiles_per_image;
    const int s = (tile - batch * tiles_per_image) * kBackwardThreads + tid;

    if constexpr (BiasMode == 1) {
        for (int i = tid; i < kWarps * kHistChannels; i += kBackwardThreads) {
            hist[i] = 0.0f;
        }
        __syncthreads();
    }

    if (s < plane) {
        const int64_t i = static_cast<int64_t>(batch) * plane + s;
        const float a = inner[i];
        const float y = out[i];
        const float g1 = grad[i] * (1.0f - y * y);
        const float g = g1 * (1.0f - a * a);
        const int c = winner[i];

        if (grad_x != nullptr) {
            grad_x[(static_cast<int64_t>(batch) * channels + c) * plane + s] = g;
        }
        if constexpr (BiasMode == 1) {
            atomicAdd(&hist[(tid >> 5) * kHistChannels + c], g);
        } else if constexpr (BiasMode == 2) {
            const int shard = tile & (kBiasShards - 1);
            atomicAdd(partial_bias + static_cast<int64_t>(shard) * channels + c, g);
        }
    }

    if constexpr (BiasMode == 1) {
        __syncthreads();
        if (tid < channels) {
            float sum = hist[tid];
            #pragma unroll
            for (int warp = 1; warp < kWarps; ++warp) {
                sum += hist[warp * kHistChannels + tid];
            }
            partial_bias[static_cast<int64_t>(tile) * channels + tid] = sum;
        }
    }
}

}  // namespace

std::vector<at::Tensor> bias_min_tanh2_forward(
    const at::Tensor& x, const at::Tensor& bias, bool save) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat &&
                x.dim() == 4 && x.is_contiguous(),
                "expected contiguous FP32 CUDA convolution output");
    TORCH_CHECK(bias.device() == x.device() && bias.scalar_type() == at::kFloat &&
                bias.dim() == 1 && bias.is_contiguous() && bias.numel() == x.size(1),
                "expected a contiguous FP32 bias on the same CUDA device");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const auto n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    const int64_t plane64 = h * w;
    TORCH_CHECK(c > 0 && c <= INT_MAX && plane64 <= INT_MAX - 511,
                "unsupported convolution output dimensions");
    const int plane = static_cast<int>(plane64);
    auto out = at::empty({n, 1, h, w}, x.options());
    at::Tensor inner, winner;
    if (save) {
        inner = at::empty_like(out);
        winner = at::empty({n, 1, h, w}, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const float* xp = x.data_ptr<float>();
        const float* bp = bias.data_ptr<float>();
        float* yp = out.data_ptr<float>();
        const bool vec4 = (plane % 4 == 0) &&
                          (reinterpret_cast<uintptr_t>(xp) % 16 == 0);
        if (save) {
            float* ap = inner.data_ptr<float>();
            int* wp = winner.data_ptr<int>();
            if (vec4) {
                launch_forward<true, true>(xp, bp, yp, ap, wp, n, c, plane, stream);
            } else {
                launch_forward<true, false>(xp, bp, yp, ap, wp, n, c, plane, stream);
            }
        } else {
            if (vec4) {
                launch_forward<false, true>(
                    xp, bp, yp, nullptr, nullptr, n, c, plane, stream);
            } else {
                launch_forward<false, false>(
                    xp, bp, yp, nullptr, nullptr, n, c, plane, stream);
            }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save) {
        return {out, inner, winner};
    }
    return {out};
}

std::vector<at::Tensor> bias_min_tanh2_backward(
    const at::Tensor& grad, const at::Tensor& inner, const at::Tensor& out,
    const at::Tensor& winner, int64_t channels, bool need_x, bool need_bias) {
    const c10::cuda::CUDAGuard guard(out.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(out.get_device()).stream();
    const auto n = out.size(0), h = out.size(2), w = out.size(3);
    const int plane = static_cast<int>(h * w);
    at::Tensor grad_x, grad_bias;
    if (need_x) {
        grad_x = at::zeros({n, channels, h, w}, out.options());
    }
    if (out.numel() == 0) {
        if (need_bias) {
            grad_bias = at::zeros({channels}, out.options());
        }
        return {grad_x, grad_bias};
    }

    const auto g = grad.contiguous();
    const int tiles = (plane + kBackwardThreads - 1) / kBackwardThreads;
    const int64_t blocks = n * tiles;
    TORCH_CHECK(blocks <= INT_MAX, "backward CUDA grid is too large");
    const unsigned grid = static_cast<unsigned>(blocks);
    float* dx = need_x ? grad_x.data_ptr<float>() : nullptr;
    const float* gp = g.data_ptr<float>();
    const float* ap = inner.data_ptr<float>();
    const float* yp = out.data_ptr<float>();
    const int* wp = winner.data_ptr<int>();

    if (need_bias) {
        at::Tensor partial;
        if (channels <= kHistChannels) {
            partial = at::empty({blocks, channels}, out.options());
            bias_min_tanh2_backward_kernel<1>
                <<<grid, kBackwardThreads, 0, stream>>>(
                    gp, ap, yp, wp, dx, partial.data_ptr<float>(),
                    channels, plane, tiles);
        } else {
            partial = at::zeros({kBiasShards, channels}, out.options());
            bias_min_tanh2_backward_kernel<2>
                <<<grid, kBackwardThreads, 0, stream>>>(
                    gp, ap, yp, wp, dx, partial.data_ptr<float>(),
                    channels, plane, tiles);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        grad_bias = at::sum(partial, at::IntArrayRef{0});
    } else if (need_x) {
        bias_min_tanh2_backward_kernel<0>
            <<<grid, kBackwardThreads, 0, stream>>>(
                gp, ap, yp, wp, dx, nullptr, channels, plane, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {grad_x, grad_bias};
}
"""


_ext = load_inline(
    name="a100_fp32_bias_channel_min_tanh2",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["bias_min_tanh2_forward", "bias_min_tanh2_backward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class _BiasMinTanh2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        out, inner, winner = _ext.bias_min_tanh2_forward(x, bias, True)
        ctx.save_for_backward(inner, out, winner)
        ctx.channels = x.size(1)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        inner, out, winner = ctx.saved_tensors
        need_x, need_bias = ctx.needs_input_grad
        dx, db = _ext.bias_min_tanh2_backward(
            grad_out, inner, out, winner, ctx.channels, need_x, need_bias
        )
        return dx if need_x else None, db if need_bias else None


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        padding = conv.padding
        if conv.padding_mode != "zeros":
            x = F.pad(x, conv._reversed_padding_repeated_twice, mode=conv.padding_mode)
            padding = (0, 0)

        z = F.conv2d(
            x, conv.weight, None, conv.stride, padding, conv.dilation, conv.groups
        ).contiguous()
        bias = conv.bias.contiguous()

        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            return _BiasMinTanh2.apply(z, bias)
        return _ext.bias_min_tanh2_forward(z, bias, False)[0]
