import os

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> winograd_forward(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& bias, bool save);

at::Tensor winograd_scatter_backward(
    const at::Tensor& grad, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winners);
"""


_CUDA = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int Threads = 128;
constexpr int TileX = 16;
constexpr int TileY = 8;
constexpr int Pitch = 24;
constexpr int PairWords = 8 * Pitch;
constexpr int CoeffWords = 4 * PairWords;
constexpr int StageWords = 4 * CoeffWords;
constexpr int NTiles = 8;
constexpr int TapWords = NTiles * 32;
constexpr int PackedVectors = 4 * 3 * TapWords;

struct Shape {
    int ih, iw, oh, ow;
};

struct Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update(Pick p, float v, int c) {
    // Lanes visit channels in increasing order. Preserve the first tie
    // and the first NaN, matching min(dim=1).
    return (!(v >= p.value) && !isnan(p.value)) ? Pick{v, c} : p;
}

__device__ __forceinline__ Pick quad_min(Pick p) {
    #pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, p.value, d, 4);
        const int c = __shfl_down_sync(0xffffffffu, p.channel, d, 4);
        const bool pn = isnan(p.value);
        const bool vn = isnan(v);
        if ((vn && !pn) || v < p.value ||
            (((pn && vn) || v == p.value) && c < p.channel)) {
            p = {v, c};
        }
    }
    return p;
}

template <bool Save>
__device__ __forceinline__ void write_output(
    Pick p, int64_t i, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winners[i] = p.channel;
    }
}

struct Split {
    unsigned hi, lo;
};

__device__ __forceinline__ bool outside_range(float v) {
    // The signless bit comparison also rejects infinities and NaNs.
    return (__float_as_uint(v) & 0x7fffffffu) > 0x43000000u;
}

__device__ __forceinline__ unsigned half_bits(__half2 v) {
    const __half2_raw r = v;
    return unsigned(r.x) | (unsigned(r.y) << 16);
}

__device__ __forceinline__ Split split(float2 v) {
    // Winograd input coefficients can be twice the raw magnitude.
    // Scaling by 128 keeps the high halves and residuals finite.
    const float a = v.x * 0x1p7f;
    const float b = v.y * 0x1p7f;
    const __half2 hi = __floats2half2_rn(a, b);
    const float2 h = __half22float2(hi);
    const __half2 lo = __floats2half2_rn(
        (a - h.x) * 0x1p12f, (b - h.y) * 0x1p12f);
    return {half_bits(hi), half_bits(lo)};
}

__device__ __forceinline__ float2 add(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 sub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

__device__ __forceinline__ float2 half_scale(float2 a) {
    return make_float2(a.x * 0.5f, a.y * 0.5f);
}

struct Filter {
    float2 t0, t1, t2, t3;
};

__device__ __forceinline__ Filter filter_transform(const float* f, int& bad) {
    const float2 a = make_float2(f[0], f[9]);
    const float2 b = make_float2(f[3], f[12]);
    const float2 c = make_float2(f[6], f[15]);
    bad |= outside_range(a.x) | outside_range(a.y) |
           outside_range(b.x) | outside_range(b.y) |
           outside_range(c.x) | outside_range(c.y);
    const float2 ac = add(a, c);
    return {a, half_scale(add(ac, b)), half_scale(sub(ac, b)), c};
}

__device__ __forceinline__ uint4 pack(float2 a, float2 b) {
    const Split p = split(a);
    const Split q = split(b);
    return make_uint4(p.hi, q.hi, p.lo, q.lo);
}

__global__ void pack_winograd_weights(
    const float* __restrict__ weight, uint4* __restrict__ packed,
    int* __restrict__ bad_weights) {
    int bad = 0;
    for (int i = threadIdx.x; i < 3 * TapWords; i += blockDim.x) {
        const int lane = i & 31;
        const int oc = 8 * ((i >> 5) & 7) + (lane >> 2);
        const int ic = 2 * (lane & 3);
        const int sx = i / TapWords;
        const float* f = weight + (oc * 16 + ic) * 9 + sx;

        const Filter a = filter_transform(f, bad);
        const Filter b = filter_transform(f + 8 * 9, bad);
        packed[i] = pack(a.t0, b.t0);
        packed[i + 3 * TapWords] = pack(a.t1, b.t1);
        packed[i + 6 * TapWords] = pack(a.t2, b.t2);
        packed[i + 9 * TapWords] = pack(a.t3, b.t3);
    }
    const int any_bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) *bad_weights = any_bad;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

template <bool Edge>
__device__ __forceinline__ float2 load_pair(
    const float* image, int64_t plane, Shape g, int y, int x, int& bad) {
    float2 v = make_float2(0.0f, 0.0f);
    if (!Edge || (y < g.ih && x < g.iw)) {
        const int64_t i = int64_t(y) * g.iw + x;
        v = make_float2(image[i], image[i + plane]);
    }
    bad |= outside_range(v.x) | outside_range(v.y);
    return v;
}

__device__ __forceinline__ void put(
    float2 v, int i, unsigned* hi, unsigned* lo) {
    const Split s = split(v);
    hi[i] = s.hi;
    lo[i] = s.lo;
}

__device__ __forceinline__ void stage_transform(
    float2 a, float2 b, float2 c, float2 d,
    int i, unsigned* hi, unsigned* lo) {
    put(sub(a, c), i, hi, lo);
    put(add(b, c), i + CoeffWords, hi, lo);
    put(sub(c, b), i + 2 * CoeffWords, hi, lo);
    put(sub(b, d), i + 3 * CoeffWords, hi, lo);
}

template <bool Edge>
__device__ __forceinline__ void stage_input(
    const float* xn, int64_t plane, Shape g, int by, int bx,
    unsigned* hi, unsigned* lo, int& bad) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dx = lane & 15;
    // The two half-warps each load 16 consecutive NCHW elements and
    // write disjoint shared-memory banks.
    const int pair = (warp >> 1) * 4 + (warp & 1) + 2 * (lane >> 4);
    const float* image = xn + int64_t(2 * pair) * plane;
    const int x = bx + dx;

    float2 a = load_pair<Edge>(image, plane, g, by, x, bad);
    float2 b = load_pair<Edge>(image, plane, g, by + 1, x, bad);

    // Reuse two raw rows between consecutive F(2,3) transforms.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 c = load_pair<Edge>(
            image, plane, g, by + 2 * q + 2, x, bad);
        const float2 d = load_pair<Edge>(
            image, plane, g, by + 2 * q + 3, x, bad);
        stage_transform(a, b, c, d, q * PairWords + pair * Pitch + dx,
                        hi, lo);
        a = c;
        b = d;
    }

    if (tid < 64) {
        const int q = tid >> 4;
        const int p = (tid & 15) >> 1;
        const int hx = TileX + (tid & 1);
        const int y = by + 2 * q;
        const float* halo = xn + int64_t(2 * p) * plane;
        const float2 h0 = load_pair<Edge>(halo, plane, g, y, bx + hx, bad);
        const float2 h1 = load_pair<Edge>(halo, plane, g, y + 1, bx + hx, bad);
        const float2 h2 = load_pair<Edge>(halo, plane, g, y + 2, bx + hx, bad);
        const float2 h3 = load_pair<Edge>(halo, plane, g, y + 3, bx + hx, bad);
        stage_transform(h0, h1, h2, h3, q * PairWords + p * Pitch + hx,
                        hi, lo);
    }
}

struct Frag {
    unsigned r0, r1, r2, r3;
};

__device__ __forceinline__ Frag load_frag(const unsigned* p) {
    return {p[0], p[8], p[4 * Pitch], p[4 * Pitch + 8]};
}

__device__ __forceinline__ void mma(
    float (&d)[4], const Frag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b0), "r"(b1));
}

template <int T, int P>
__device__ __forceinline__ void product(
    const unsigned* hi, const unsigned* lo, const uint4* packed,
    int a, int b, float (&high)[P][4]) {
    float cross[P][4] = {};
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) high[j][k] = 0.0f;
    }

    const uint4* w = packed + T * 3 * TapWords + b;
    a += T * CoeffWords;

    // Horizontal convolution remains direct. All three taps accumulate
    // into the same transformed coefficient before the inverse transform.
    #pragma unroll 1
    for (int s = 0; s < 3; ++s) {
        const Frag h = load_frag(hi + a + s);
        const Frag l = load_frag(lo + a + s);
        #pragma unroll
        for (int j = 0; j < P; ++j) {
            const uint4 f = __ldg(w + s * TapWords + j * 32);
            mma(high[j], h, f.x, f.y);
            mma(cross[j], h, f.z, f.w);
            mma(cross[j], l, f.x, f.y);
        }
    }

    #pragma unroll
    for (int j = 0; j < P; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            high[j][k] = __fmaf_rn(cross[j][k], 0x1p-12f, high[j][k]);
        }
    }
}

__device__ __forceinline__ void update_row(
    Pick& left, Pick& right, const float (&v)[4], int c, float b0, float b1) {
    // Undo the two factors of 128 and add bias exactly once.
    left = update(left, __fmaf_rn(v[0], 0x1p-14f, b0), c);
    left = update(left, __fmaf_rn(v[1], 0x1p-14f, b1), c + 1);
    right = update(right, __fmaf_rn(v[2], 0x1p-14f, b0), c);
    right = update(right, __fmaf_rn(v[3], 0x1p-14f, b1), c + 1);
}

template <int P>
__device__ __forceinline__ void visit_panel(
    const unsigned* hi, const unsigned* lo, const uint4* packed,
    const float* bias, int a, int lane, int panel,
    Pick& p0, Pick& q0, Pick& p1, Pick& q1) {
    const int b = panel * 32 + lane;
    const int c0 = panel * 8 + 2 * (lane & 3);

    float upper[P][4], lower[P][4], tmp[P][4];
    product<1, P>(hi, lo, packed, a, b, upper);
    product<2, P>(hi, lo, packed, a, b, tmp);

    #pragma unroll
    for (int j = 0; j < P; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            lower[j][k] = upper[j][k] - tmp[j][k];
            upper[j][k] += tmp[j][k];
        }
    }

    product<0, P>(hi, lo, packed, a, b, tmp);
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) upper[j][k] += tmp[j][k];
        const int c = c0 + 8 * j;
        update_row(p0, q0, upper[j], c, bias[c], bias[c + 1]);
    }

    product<3, P>(hi, lo, packed, a, b, tmp);
    #pragma unroll
    for (int j = 0; j < P; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) lower[j][k] -= tmp[j][k];
        const int c = c0 + 8 * j;
        update_row(p1, q1, lower[j], c, bias[c], bias[c + 1]);
    }
}

// Exceptional tiles are evaluated by the same four-lane output groups.
// Each lane handles every fourth channel using FP32 FMAs.
__device__ __noinline__ Pick exceptional_pick(
    const float* xn, const float* w, const float* bias,
    Shape g, int y, int x, int lane) {
    Pick p{CUDART_INF_F, lane};
    if (y >= g.oh || x >= g.ow) return p;

    const int64_t plane = int64_t(g.ih) * g.iw;
    const float* base = xn + int64_t(y) * g.iw + x;
    for (int oc = lane; oc < 64; oc += 4) {
        float sum = 0.0f;
        #pragma unroll 1
        for (int ic = 0; ic < 16; ++ic) {
            const float* image = base + int64_t(ic) * plane;
            const float* f = w + (oc * 16 + ic) * 9;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    sum = __fmaf_rn(image[int64_t(r) * g.iw + s],
                                    f[r * 3 + s], sum);
                }
            }
        }
        p = update(p, __fadd_rn(sum, bias[oc]), oc);
    }
    return p;
}

#endif

template <bool Save>
__global__ __launch_bounds__(Threads, 4) void winograd_conv_min_tanh(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, const uint4* __restrict__ packed,
    const int* __restrict__ bad_weights, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Shape g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 24 KiB total, for four coefficients and four adjacent row pairs.
    __shared__ unsigned hi[StageWords];
    __shared__ unsigned lo[StageWords];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane >> 2;
    const int sublane = lane & 3;
    const int n = blockIdx.z;
    const int by = int(blockIdx.y) * TileY;
    const int bx = int(blockIdx.x) * TileX;
    const int y = by + 2 * warp;
    const int ox = bx + quad;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const float* xn = x + int64_t(n) * 16 * plane;

    int exceptional = __ldg(bad_weights);
    if (!exceptional) {
        int bad_input = 0;
        if (by + 9 < g.ih && bx + 17 < g.iw) {
            stage_input<false>(xn, plane, g, by, bx, hi, lo, bad_input);
        } else {
            stage_input<true>(xn, plane, g, by, bx, hi, lo, bad_input);
        }
        exceptional = __syncthreads_or(bad_input);
    }
    if (y >= g.oh) return;  // Warp-uniform; after the block vote.

    const int c = 2 * sublane;
    Pick p0{CUDART_INF_F, c}, q0{CUDART_INF_F, c};
    Pick p1{CUDART_INF_F, c}, q1{CUDART_INF_F, c};

    if (exceptional) {
        p0 = exceptional_pick(xn, w, bias, g, y, ox, sublane);
        q0 = exceptional_pick(xn, w, bias, g, y, ox + 8, sublane);
        p1 = exceptional_pick(xn, w, bias, g, y + 1, ox, sublane);
        q1 = exceptional_pick(xn, w, bias, g, y + 1, ox + 8, sublane);
    } else {
        const int a = warp * PairWords + sublane * Pitch + quad;
        // Bound live FP32 accumulators with two 24-channel panels and
        // one 16-channel panel.
        #pragma unroll 1
        for (int panel = 0; panel < 6; panel += 3) {
            visit_panel<3>(hi, lo, packed, bias, a, lane, panel, p0, q0, p1, q1);
        }
        visit_panel<2>(hi, lo, packed, bias, a, lane, 6, p0, q0, p1, q1);
    }

    p0 = quad_min(p0);
    q0 = quad_min(q0);
    p1 = quad_min(p1);
    q1 = quad_min(q1);

    if (sublane == 0) {
        const int64_t i = (int64_t(n) * g.oh + y) * g.ow + ox;
        if (ox < g.ow) write_output<Save>(p0, i, out, first, winners);
        if (ox + 8 < g.ow) write_output<Save>(q0, i + 8, out, first, winners);
        if (y + 1 < g.oh) {
            const int64_t j = i + g.ow;
            if (ox < g.ow) write_output<Save>(p1, j, out, first, winners);
            if (ox + 8 < g.ow) {
                write_output<Save>(q1, j + 8, out, first, winners);
            }
        }
    }
#endif
}

template <typename Index>
__global__ void tanh2_grad_scatter(
    const float* __restrict__ grad, const float* __restrict__ out,
    const float* __restrict__ first, const int* __restrict__ winners,
    float* __restrict__ grad_conv, Index count, Index spatial, Index ow,
    bool dense, int64_t sn, int64_t sy, int64_t sx) {
    const Index step = Index(gridDim.x) * blockDim.x;
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += step) {
        const Index n = i / spatial;
        const Index p = i - n * spatial;
        int64_t gi = i;
        if (!dense) {
            const Index y = p / ow;
            const Index x = p - y * ow;
            gi = int64_t(n) * sn + int64_t(y) * sy + int64_t(x) * sx;
        }
        const float t = first[i];
        const float o = out[i];
        const float g = grad[gi] * __fmaf_rn(-o, o, 1.0f);
        const int64_t dst = (int64_t(n) * 64 + winners[i]) * spatial + p;
        grad_conv[dst] = g * __fmaf_rn(-t, t, 1.0f);
    }
}

}  // namespace

std::vector<at::Tensor> winograd_forward(
    const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& bias, bool save) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() &&
                bias.device() == x.device(), "expected tensors on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == 16 &&
                weight.dim() == 4 && weight.size(0) == 64 &&
                weight.size(1) == 16 && weight.size(2) == 3 &&
                weight.size(3) == 3 && bias.dim() == 1 && bias.size(0) == 64,
                "expected NCHW input and a 64x16x3x3 filter with bias");
    TORCH_CHECK(x.size(0) <= 65535 &&
                x.size(2) >= 3 && x.size(2) <= int64_t(TileY) * 65535 + 2 &&
                x.size(3) >= 3 &&
                x.size(3) <= std::numeric_limits<int>::max() - TileX,
                "unsupported Winograd grid shape");

    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8,
                "Winograd Tensor Core kernel requires SM80 or newer");

    const Shape g{int(x.size(2)), int(x.size(3)),
                  int(x.size(2) - 2), int(x.size(3) - 2)};
    const auto sizes = {x.size(0), int64_t(1), int64_t(g.oh), int64_t(g.ow)};
    auto out = at::empty(sizes, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(sizes, x.options());
        winners = at::empty(sizes, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto xc = x.resolve_neg().contiguous();
        const auto wc = weight.resolve_neg().contiguous();
        const auto bc = bias.resolve_neg().contiguous();
        auto storage = at::empty({4 * PackedVectors + 1},
                                 x.options().dtype(at::kInt));
        int* raw = storage.data_ptr<int>();
        auto* packed = reinterpret_cast<uint4*>(raw);
        int* bad = raw + 4 * PackedVectors;
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

        pack_winograd_weights<<<1, 256, 0, stream>>>(
            wc.data_ptr<float>(), packed, bad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid((g.ow + TileX - 1) / TileX,
                        (g.oh + TileY - 1) / TileY, x.size(0));
        if (save) {
            winograd_conv_min_tanh<true><<<grid, Threads, 0, stream>>>(
                xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(),
                packed, bad, out.data_ptr<float>(), first.data_ptr<float>(),
                winners.data_ptr<int>(), g);
        } else {
            winograd_conv_min_tanh<false><<<grid, Threads, 0, stream>>>(
                xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(),
                packed, bad, out.data_ptr<float>(), nullptr, nullptr, g);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save) return {out, first, winners};
    return {out};
}

at::Tensor winograd_scatter_backward(
    const at::Tensor& grad, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winners) {
    const c10::cuda::CUDAGuard guard(out.device());
    const int64_t n = out.size(0), oh = out.size(2), ow = out.size(3);
    auto grad_conv = at::zeros({n, 64, oh, ow}, out.options());
    const int64_t count = out.numel();
    if (count == 0) return grad_conv;

    const auto gc = grad.resolve_neg();
    const auto stream = c10::cuda::getCurrentCUDAStream(out.get_device()).stream();
    constexpr int block = 256;
    const int blocks = int(std::min<int64_t>((count - 1) / block + 1, 65535));
    const float* gp = gc.data_ptr<float>();
    const float* op = out.data_ptr<float>();
    const float* fp = first.data_ptr<float>();
    const int* wp = winners.data_ptr<int>();
    float* cp = grad_conv.data_ptr<float>();

    if (count <= std::numeric_limits<int>::max() / 2) {
        tanh2_grad_scatter<int><<<blocks, block, 0, stream>>>(
            gp, op, fp, wp, cp, int(count), int(oh * ow), int(ow),
            gc.is_contiguous(), gc.stride(0), gc.stride(2), gc.stride(3));
    } else {
        tanh2_grad_scatter<int64_t><<<blocks, block, 0, stream>>>(
            gp, op, fp, wp, cp, count, oh * ow, ow,
            gc.is_contiguous(), gc.stride(0), gc.stride(2), gc.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_conv;
}
"""


_report_ptxas = os.environ.get("CONV_MIN_PTXAS_REPORT") == "1"
_ext = load_inline(
    name="vertical_f23_conv_min_tanh_panel332",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["winograd_forward", "winograd_scatter_backward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _report_ptxas else []),
    verbose=_report_ptxas,
)


class _WinogradConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        out, first, winners = _ext.winograd_forward(x, weight, bias, True)
        ctx.save_for_backward(x, weight, out, first, winners)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, out, first, winners = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad

        grad_conv = _ext.winograd_scatter_backward(
            grad_out, out, first, winners
        )
        grad_bias = grad_conv.sum(dim=(0, 2, 3)) if need_b else None
        grad_x = grad_weight = None
        if need_x or need_w:
            grad_x, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_conv, x, weight, None,
                (1, 1), (0, 0), (1, 1), False, (0, 0), 1,
                (need_x, need_w, False),
            )
        return grad_x, grad_weight, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        c = self.conv
        w, b = c.weight, c.bias
        if not (
            x.is_cuda and x.dtype == torch.float32 and x.ndim == 4
            and x.shape[1] == 16
            and tuple(w.shape) == (64, 16, 3, 3)
            and w.device == x.device and w.dtype == torch.float32
            and b is not None and b.device == x.device and b.dtype == torch.float32
            and c.stride == (1, 1) and c.padding == (0, 0)
            and c.dilation == (1, 1) and c.groups == 1
            and c.padding_mode == "zeros"
            and x.shape[0] <= 65535
            and 3 <= x.shape[2] <= 8 * 65535 + 2
            and 3 <= x.shape[3] <= 2**31 - 1 - 16
            and not torch.is_autocast_enabled("cuda")
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        ):
            return c(x).min(dim=1, keepdim=True).values.tanh().tanh()

        if torch.is_grad_enabled() and (
            x.requires_grad or w.requires_grad or b.requires_grad
        ):
            return _WinogradConvMinTanh.apply(x, w, b)
        return _ext.winograd_forward(x, w, b, False)[0]
