import os

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> fused_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save);

at::Tensor make_conv_grad(
    const at::Tensor& grad_out, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winner, int64_t channels);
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
constexpr int kPositions = 128;
constexpr int kIn = 16;
constexpr int kOut = 64;
constexpr int kPacked = 9 * kIn * kOut;
constexpr int kInputPitch = 132;
constexpr int kChannelGroups = 4;
constexpr int kColumnPairs = kPositions / 2;

constexpr int kRecomputeKey = INT_MIN;
constexpr int kNaNKey = INT_MIN + 1;

struct Geometry {
    int64_t n, ci, co, h, w, kh, kw, oh, ow;
    int64_t sy, sx, py, px, dy, dx, groups;
    int64_t xs[4], ws[4];
};

struct MinResult {
    float value;
    int channel;
};

template <bool Save>
__device__ __forceinline__ void update(
    MinResult& best, float value, int channel) {
    // In channel order, retain the first tie and the first NaN.
    const bool take = !(value >= best.value) && !isnan(best.value);
    best.value = take ? value : best.value;
    if constexpr (Save) best.channel = take ? channel : best.channel;
}

template <bool Save>
__device__ __forceinline__ void finish(
    MinResult best, int64_t index, float* out, float* first, int* winners) {
    const float t = tanhf(best.value);
    out[index] = tanhf(t);
    if constexpr (Save) {
        first[index] = t;
        winners[index] = best.channel;
    }
}

// General fused FP32 convolution, also used for positions whose MMA
// result is nonfinite before adding bias.
template <bool Save>
__device__ __noinline__ MinResult direct_position(
    const float* x, const float* weight, const float* bias,
    const Geometry& g, int64_t n, int64_t r, int64_t s) {
    const int64_t in_group = g.ci / g.groups;
    const int64_t out_group = g.co / g.groups;
    const int64_t h0 = r * g.sy - g.py;
    const int64_t w0 = s * g.sx - g.px;
    MinResult best{CUDART_INF_F, 0};

    for (int oc = 0; oc < g.co; ++oc) {
        const int64_t ic0 = (oc / out_group) * in_group;
        const float* src = x + n * g.xs[0] + ic0 * g.xs[1];
        const float* filter = weight + int64_t(oc) * g.ws[0];
        float value = 0.0f;

        for (int64_t ic = 0; ic < in_group; ++ic) {
            const float* ci = src + ic * g.xs[1];
            const float* wi = filter + ic * g.ws[1];
            for (int64_t y = 0; y < g.kh; ++y) {
                const int64_t iy = h0 + y * g.dy;
                if (iy < 0 || iy >= g.h) continue;
                for (int64_t xk = 0; xk < g.kw; ++xk) {
                    const int64_t ix = w0 + xk * g.dx;
                    if (ix < 0 || ix >= g.w) continue;
                    value = __fmaf_rn(
                        ci[iy * g.xs[2] + ix * g.xs[3]],
                        wi[y * g.ws[2] + xk * g.ws[3]], value);
                }
            }
        }
        update<Save>(best, __fadd_rn(value, bias[oc]), oc);
    }
    return best;
}

template <bool Save>
__global__ void direct_forward(
    const float* x, const float* w, const float* b, float* out,
    float* first, int* winners, const __grid_constant__ Geometry g,
    int64_t count) {
    const int64_t plane = g.oh * g.ow;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t n = i / plane;
        const int64_t p = i - n * plane;
        const int64_t r = p / g.ow;
        const int64_t s = p - r * g.ow;
        finish<Save>(direct_position<Save>(x, w, b, g, n, r, s),
                     i, out, first, winners);
    }
}

__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned u;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
    return u;
}

__device__ __forceinline__ uint2 split(float x) {
    const unsigned hi = to_tf32(x);
    return make_uint2(hi, to_tf32(__fsub_rn(x, __uint_as_float(hi))));
}

// Pack one contiguous 32-lane segment per MMA weight register.
__global__ void pack_weights(const float* weight, uint2* packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kPacked) return;
    const int lane = i & 31;
    const int reg = (i >> 5) & 3;
    const int oc_group = (i >> 7) & 3;
    const int k_group = (i >> 9) & 1;
    const int tap = i >> 10;
    const int oc = 16 * oc_group + (lane >> 2) + 8 * (reg & 1);
    const int ic = 8 * k_group + (lane & 3) + 4 * (reg >> 1);
    packed[i] = split(weight[(oc * kIn + ic) * 9 + tap]);
}

__device__ __forceinline__ void mma(
    float4& d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool Save>
struct PartialTile {
    int2 keys[kChannelGroups][kColumnPairs];
};

template <>
struct PartialTile<true> {
    int2 keys[kChannelGroups][kColumnPairs];
    int2 winners[kChannelGroups][kColumnPairs];
};

template <bool Save>
union SharedTile {
    uint2 input[kIn * kInputPitch];
    PartialTile<Save> partials;
};

__device__ __forceinline__ int candidate_key(
    float hi, float correction, float bias) {
    const float pre = __fadd_rn(hi, correction);
    const float post = __fadd_rn(pre, bias);
    constexpr unsigned kAbsMask = 0x7fffffffu;
    constexpr unsigned kInfBits = 0x7f800000u;

    const unsigned pre_abs = __float_as_uint(pre) & kAbsMask;
    const int bits = __float_as_int(post);
    const unsigned post_abs = static_cast<unsigned>(bits) & kAbsMask;

    // Flip the magnitude bits of negative values so signed integer order
    // matches numerical order. Canonicalize both signed zeros to key 0.
    const int ordered = bits ^ (bits < 0 ? INT_MAX : 0);
    const int ordinary = post_abs == 0 ? 0 : ordered;
    const int post_key = post_abs > kInfBits ? kNaNKey : ordinary;
    return pre_abs >= kInfBits ? kRecomputeKey : post_key;
}

__device__ __forceinline__ float decode_key(int key) {
    if (key == kNaNKey) return CUDART_NAN_F;
    return __int_as_float(key ^ (key < 0 ? INT_MAX : 0));
}

struct ColumnMin {
    int key;
    int channel;
};

template <bool Save>
__device__ __forceinline__ ColumnMin reduce_column(
    unsigned mask, int lower, int upper, int channel) {
    const int local = lower < upper ? lower : upper;
    const int best = __reduce_min_sync(mask, local);
    if constexpr (Save) {
        // This lane owns channel and channel + 8. Prefer the former
        // on a local tie, then take the lowest matching ID in the mask.
        const int id = lower == best ? channel :
                       (upper == best ? channel + 8 : INT_MAX);
        return {best, __reduce_min_sync(mask, id)};
    } else {
        return {best, 0};
    }
}

template <bool Save, bool Fixed256>
__global__ __launch_bounds__(kThreads, 2) void tiled_forward(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const uint2* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    __shared__ SharedTile<Save> tile;
    __shared__ float shared_bias[kOut];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_group = lane >> 2;
    const int lane_k = lane & 3;
    const int oc_group = warp & 3;
    const int warp_col = (warp >> 2) * 64;
    const int n = blockIdx.z;
    const int r = blockIdx.y;
    const int64_t s0 = int64_t(blockIdx.x) * kPositions;
    const int64_t width = Fixed256 ? 256 : g.w;
    const int64_t out_width = Fixed256 ? 254 : g.ow;
    const int64_t in_plane = Fixed256 ? 65536 : g.h * g.w;
    const int64_t out_height = Fixed256 ? 254 : g.oh;

    if (tid < kOut) shared_bias[tid] = bias[tid];

    float4 hi[8], correction[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        hi[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        correction[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    #pragma unroll 1
    for (int kh = 0; kh < 3; ++kh) {
        const float* row = x + int64_t(n) * kIn * in_plane +
                           int64_t(r + kh) * width + s0;
        const int col = tid & 127;
        const bool valid = Fixed256 || s0 + col < width;

        // Stage one input row for all three horizontal taps.
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ic = (tid >> 7) + 2 * j;
            uint2 pair = make_uint2(0, 0);
            if (valid) pair = split(row[int64_t(ic) * in_plane + col]);
            tile.input[ic * kInputPitch + col] = pair;
        }
        if (tid < 2 * kIn) {
            const int ic = tid >> 1;
            const int halo = kPositions + (tid & 1);
            const bool valid_halo = Fixed256 ? blockIdx.x == 0 : s0 + halo < width;
            uint2 pair = make_uint2(0, 0);
            if (valid_halo) pair = split(row[int64_t(ic) * in_plane + halo]);
            tile.input[ic * kInputPitch + halo] = pair;
        }
        __syncthreads();

        #pragma unroll 1
        for (int kw = 0; kw < 3; ++kw) {
            const int tap = kh * 3 + kw;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint2* a = packed + tap * 1024 + k * 512 +
                                 oc_group * 128 + lane;
                const uint2 a0 = __ldg(a);
                const uint2 a1 = __ldg(a + 32);
                const uint2 a2 = __ldg(a + 64);
                const uint2 a3 = __ldg(a + 96);
                const uint2* in = tile.input + (8 * k + lane_k) * kInputPitch +
                                  warp_col + lane_group + kw;

                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint2 b0 = in[8 * j];
                    const uint2 b1 = in[8 * j + 4 * kInputPitch];
                    mma(hi[j], a0.x, a1.x, a2.x, a3.x, b0.x, b1.x);
                    mma(correction[j], a0.y, a1.y, a2.y, a3.y, b0.x, b1.x);
                    mma(correction[j], a0.x, a1.x, a2.x, a3.x, b0.y, b1.y);
                }
            }
        }
        // On the final iteration this also ends all use of tile.input.
        __syncthreads();
    }

    const int channel = oc_group * 16 + lane_group;
    const float bias_lo = shared_bias[channel];
    const float bias_hi = shared_bias[channel + 8];
    const unsigned mask = 0x11111111u << lane_k;
    const int pair_base = warp_col / 2 + lane_k;

    // A mask names the eight lanes with the same lane_k. Each lane
    // contributes two channels for each of its two adjacent columns.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 h = hi[j];
        const float4 c = correction[j];
        const ColumnMin left = reduce_column<Save>(
            mask, candidate_key(h.x, c.x, bias_lo),
            candidate_key(h.z, c.z, bias_hi), channel);
        const ColumnMin right = reduce_column<Save>(
            mask, candidate_key(h.y, c.y, bias_lo),
            candidate_key(h.w, c.w, bias_hi), channel);
        if (lane_group == 0) {
            const int pair = pair_base + 4 * j;
            tile.partials.keys[oc_group][pair] = make_int2(left.key, right.key);
            if constexpr (Save) {
                tile.partials.winners[oc_group][pair] =
                    make_int2(left.channel, right.channel);
            }
        }
    }
    __syncthreads();

    const int64_t col = s0 + tid;
    if (tid < kPositions && col < out_width) {
        const int pair = tid >> 1;
        const bool odd = (tid & 1) != 0;
        const int2 first_pair = tile.partials.keys[0][pair];
        int best_key = odd ? first_pair.y : first_pair.x;
        int best_group = 0;

        // Strict comparison keeps the lowest channel group on ties.
        #pragma unroll
        for (int group = 1; group < kChannelGroups; ++group) {
            const int2 keys = tile.partials.keys[group][pair];
            const int key = odd ? keys.y : keys.x;
            if constexpr (Save) {
                best_group = key < best_key ? group : best_group;
            }
            best_key = key < best_key ? key : best_key;
        }

        MinResult best;
        if (best_key == kRecomputeKey) {
            best = direct_position<Save>(x, weight, bias, g, n, r, col);
        } else {
            best.value = decode_key(best_key);
            best.channel = 0;
            if constexpr (Save) {
                const int2 ids = tile.partials.winners[best_group][pair];
                best.channel = odd ? ids.y : ids.x;
            }
        }
        const int64_t dst = (int64_t(n) * out_height + r) * out_width + col;
        finish<Save>(best, dst, out, first, winners);
    }
}

inline int grid_size(int64_t count) {
    return static_cast<int>(std::min<int64_t>(
        65535, 1 + (count - 1) / kThreads));
}

template <bool Save>
void launch_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const Geometry& g, at::Tensor& out, at::Tensor& first,
    at::Tensor& winners, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    const bool tiled =
        g.ci == kIn && g.co == kOut && g.kh == 3 && g.kw == 3 &&
        g.sy == 1 && g.sx == 1 && g.py == 0 && g.px == 0 &&
        g.dy == 1 && g.dx == 1 && g.groups == 1 &&
        g.n <= 65535 && g.oh <= 65535 && g.ow <= INT_MAX &&
        x.is_contiguous() && weight.is_contiguous();

    if (!tiled) {
        direct_forward<Save><<<grid_size(out.numel()), kThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g, out.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Repack every call so in-place parameter edits remain visible.
    auto storage = at::empty({2 * kPacked}, weight.options().dtype(at::kInt));
    auto* packed = reinterpret_cast<uint2*>(storage.data_ptr<int>());
    pack_weights<<<(kPacked + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        wp, packed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid(
        static_cast<unsigned>((g.ow + kPositions - 1) / kPositions),
        static_cast<unsigned>(g.oh), static_cast<unsigned>(g.n));
    if (g.h == 256 && g.w == 256) {
        tiled_forward<Save, true><<<grid, kThreads, 0, stream>>>(
            xp, wp, packed, bp, op, fp, ip, g);
    } else {
        tiled_forward<Save, false><<<grid, kThreads, 0, stream>>>(
            xp, wp, packed, bp, op, fp, ip, g);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Contiguous>
__global__ void scatter_tanh_grad(
    const float* grad, const float* out, const float* first, const int* winner,
    float* dense, int64_t count, int64_t plane, int64_t width, int64_t channels,
    int64_t sn, int64_t sh, int64_t sw) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t n = i / plane;
        const int64_t pos = i - n * plane;
        int64_t gi = i;
        if constexpr (!Contiguous) {
            const int64_t r = pos / width;
            gi = n * sn + r * sh + (pos - r * width) * sw;
        }
        const float t = out[i];
        const float f = first[i];
        const float d = grad[gi] * (1.0f - t * t);
        dense[(n * channels + winner[i]) * plane + pos] = d * (1.0f - f * f);
    }
}

}  // namespace

std::vector<at::Tensor> fused_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() &&
                bias.device() == x.device(), "expected tensors on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and one-dimensional bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "expected two-dimensional convolution arguments");

    Geometry g{};
    g.n = x.size(0); g.ci = x.size(1);
    g.h = x.size(2); g.w = x.size(3);
    g.co = weight.size(0); g.kh = weight.size(2); g.kw = weight.size(3);
    g.sy = stride[0]; g.sx = stride[1];
    g.py = padding[0]; g.px = padding[1];
    g.dy = dilation[0]; g.dx = dilation[1];
    g.groups = groups;
    TORCH_CHECK(g.groups > 0 && g.ci > 0 && g.co > 0 && g.co <= INT_MAX &&
                g.ci % g.groups == 0 && g.co % g.groups == 0 &&
                weight.size(1) == g.ci / g.groups && bias.size(0) == g.co,
                "invalid convolution channels, groups, or bias");
    TORCH_CHECK(g.sy > 0 && g.sx > 0 && g.py >= 0 && g.px >= 0 &&
                g.dy > 0 && g.dx > 0 && g.kh > 0 && g.kw > 0,
                "invalid convolution geometry");
    const int64_t hy = g.h + 2 * g.py - g.dy * (g.kh - 1) - 1;
    const int64_t wx = g.w + 2 * g.px - g.dx * (g.kw - 1) - 1;
    TORCH_CHECK(hy >= 0 && wx >= 0, "kernel exceeds padded input");
    g.oh = hy / g.sy + 1;
    g.ow = wx / g.sx + 1;
    for (int i = 0; i < 4; ++i) {
        g.xs[i] = x.stride(i);
        g.ws[i] = weight.stride(i);
    }

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {g.n, int64_t(1), g.oh, g.ow};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto b = bias.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        if (save) {
            launch_forward<true>(x, weight, b, g, out, first, winners, stream);
        } else {
            launch_forward<false>(x, weight, b, g, out, first, winners, stream);
        }
    }
    if (save) return {out, first, winners};
    return {out};
}

at::Tensor make_conv_grad(
    const at::Tensor& grad_out, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winner, int64_t channels) {
    const c10::cuda::CUDAGuard guard(out.device());
    auto dense = at::empty(
        {out.size(0), channels, out.size(2), out.size(3)}, out.options());
    if (out.numel() == 0) return dense;

    const auto stream = c10::cuda::getCurrentCUDAStream(out.get_device()).stream();
    C10_CUDA_CHECK(cudaMemsetAsync(
        dense.data_ptr<float>(), 0, dense.numel() * sizeof(float), stream));
    const int64_t plane = out.size(2) * out.size(3);
    const int blocks = grid_size(out.numel());
    if (grad_out.is_contiguous()) {
        scatter_tanh_grad<true><<<blocks, kThreads, 0, stream>>>(
            grad_out.data_ptr<float>(), out.data_ptr<float>(), first.data_ptr<float>(),
            winner.data_ptr<int>(), dense.data_ptr<float>(), out.numel(),
            plane, out.size(3), channels, 0, 0, 0);
    } else {
        scatter_tanh_grad<false><<<blocks, kThreads, 0, stream>>>(
            grad_out.data_ptr<float>(), out.data_ptr<float>(), first.data_ptr<float>(),
            winner.data_ptr<int>(), dense.data_ptr<float>(), out.numel(),
            plane, out.size(3), channels,
            grad_out.stride(0), grad_out.stride(2), grad_out.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dense;
}
"""


_report_spills = os.environ.get("CUDA_REPORT_REGS") == "1"
_ext = load_inline(
    name="a100_fused_conv_min_double_tanh_warp_min_v2",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_forward", "make_conv_grad"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _report_spills else []),
    verbose=_report_spills,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winner = _ext.fused_forward(
            x, weight, bias, stride, padding, dilation, groups, True
        )
        ctx.save_for_backward(x, weight, out, first, winner)
        ctx.conv_args = stride, padding, dilation, groups
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, out, first, winner = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.conv_args
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        channels = weight.size(0)
        grad_conv = _ext.make_conv_grad(grad_out, out, first, winner, channels)

        if need_x or need_w:
            dx, dw, db = torch.ops.aten.convolution_backward.default(
                grad_conv, x, weight, [channels] if need_b else None,
                stride, padding, dilation, False, [0, 0], groups,
                [need_x, need_w, need_b],
            )
        else:
            dx, dw = None, None
            db = grad_conv.sum(dim=(0, 2, 3)) if need_b else None
        return dx, dw, db, None, None, None, None


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        args = (conv.stride, conv.padding, conv.dilation, conv.groups)
        if torch.is_grad_enabled() and (
            x.requires_grad or conv.weight.requires_grad or conv.bias.requires_grad
        ):
            return _ConvMinTanh.apply(x, conv.weight, conv.bias, *args)
        return _ext.fused_forward(x, conv.weight, conv.bias, *args, False)[0]


if __name__ == "__main__":
    # Optional A/B comparison: python optimized.py --baseline original.py
    # To inspect ptxas register and spill reports, build with CUDA_REPORT_REGS=1.
    # To profile the timed kernel without including weight packing:
    # ncu --kernel-name-base function --kernel-name regex:tiled_forward \
    #     --launch-skip 1 --launch-count 1 --section LaunchStats \
    #     --section Occupancy --section MemoryWorkloadAnalysis python optimized.py
    import argparse
    import runpy

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", help="Original source file, used only for comparison")
    options = parser.parse_args()
    baseline = runpy.run_path(options.baseline)["_ext"] if options.baseline else None

    def time_cuda(fn, warmup=8, iterations=30):
        for _ in range(warmup):
            fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    def check_edge_cases(height, width):
        src = torch.ones((1, 16, height, width), device="cuda", dtype=torch.float32)
        weight = torch.zeros((64, 16, 3, 3), device="cuda", dtype=torch.float32)
        bias = torch.zeros(64, device="cuda", dtype=torch.float32)
        args = (src, weight, bias, (1, 1), (0, 0), (1, 1), 1)

        def check(channel, value):
            out, first, ids = _ext.fused_forward(*args, True)
            expected_first = torch.full_like(first, value).tanh()
            torch.testing.assert_close(ids, torch.full_like(ids, channel))
            torch.testing.assert_close(first, expected_first, equal_nan=True)
            torch.testing.assert_close(out, expected_first.tanh(), equal_nan=True)
            inference, = _ext.fused_forward(*args, False)
            torch.testing.assert_close(inference, out, equal_nan=True)
            if baseline is not None:
                old_out, old_first, old_ids = baseline.fused_forward(*args, True)
                torch.testing.assert_close(ids, old_ids)
                torch.testing.assert_close(first, old_first, equal_nan=True)
                torch.testing.assert_close(out, old_out, equal_nan=True)

        bias[[6, 8, 17, 42]] = -1.0
        check(6, -1.0)
        bias.fill_(float("inf"))
        check(0, float("inf"))
        bias.zero_()
        bias[[13, 18, 41]] = float("nan")
        check(13, float("nan"))

        # The infinite weight makes the split-TF32 result nonfinite.
        # Direct FP32 produces +inf for that channel, not a winning NaN.
        weight[0, 0, 0, 0] = float("inf")
        check(13, float("nan"))
        bias.zero_()
        bias[9] = -1.0
        check(9, -1.0)

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda", dtype=torch.float32)
    conv = model.conv
    args = (x, conv.weight, conv.bias, conv.stride, conv.padding,
            conv.dilation, conv.groups)

    def reference():
        return conv(x).min(dim=1, keepdim=True).values.tanh().tanh()

    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        expected = reference()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        if baseline is not None:
            torch.testing.assert_close(
                baseline.fused_forward(*args, False)[0],
                expected, rtol=1e-5, atol=2e-6,
            )
        del expected

        print(f"Reference FP32: {time_cuda(reference):.3f} ms/forward")
        new_ms = time_cuda(lambda: model(x))
        print(f"Warp-min fused, including packing: {new_ms:.3f} ms/forward")
        if baseline is not None:
            old_ms = time_cuda(lambda: baseline.fused_forward(*args, False)[0])
            print(f"Original fused, including packing: {old_ms:.3f} ms/forward")
            print(f"Speedup over original fused: {old_ms / new_ms:.3f}x")

        check_edge_cases(5, 131)
        check_edge_cases(256, 256)
        print("FP32 tolerance and saved-winner edge checks passed.")
