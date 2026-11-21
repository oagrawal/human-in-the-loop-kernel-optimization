import os

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> conv_min_split16(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups,
    bool save);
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

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kTileX = 16;
constexpr int kTileY = 8;
constexpr int kInputRows = kTileY + 2;
constexpr int kCin = 16;
constexpr int kPairs = kCin / 2;
constexpr int kTaps = 9;
constexpr int kNTiles = 8;
constexpr int kPacked = kTaps * kNTiles * 32;

constexpr int kStageX = kTileX + 2;
constexpr int kRowWords = kStageX * kPairs;
constexpr int kStageWords = kInputRows * kRowWords;

__device__ __forceinline__ int stage_word(int y, int x, int pair) {
    // Swap the two 16-byte channel halves using tile-local x. The words
    // within each half stay in channel order for ldmatrix.
    return y * kRowWords + x * kPairs + (pair ^ (x & 4));
}

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update(Pick p, float v, int c) {
    // A lane visits its channels in ascending order; keep the first tie or NaN.
    return (!(v >= p.value) && !isnan(p.value)) ? Pick{v, c} : p;
}

__device__ __forceinline__ Pick merge(Pick a, Pick b) {
    const bool an = isnan(a.value);
    const bool bn = isnan(b.value);
    const bool take = (bn && !an) || (b.value < a.value) ||
        (((an && bn) || b.value == a.value) && b.channel < a.channel);
    return take ? b : a;
}

__device__ __forceinline__ Pick quad_min(Pick p) {
    #pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        const Pick q{
            __shfl_down_sync(0xffffffffu, p.value, d, 4),
            __shfl_down_sync(0xffffffffu, p.channel, d, 4)
        };
        p = merge(p, q);
    }
    return p;
}

template <bool Save>
__device__ __forceinline__ void write_pick(
    Pick p, int64_t site, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[site] = tanhf(t);
    if constexpr (Save) {
        first[site] = t;
        winners[site] = p.channel;
    }
}

// Existing FP32 path for general geometry and tiles that fail the range vote.
template <bool Fixed3x3>
__device__ __noinline__ Pick spatial_pick(
    const float* x, const float* w, const float* bias,
    const Geometry& g, int n, int oy, int ox) {
    const int64_t plane = int64_t(g.ih) * g.iw;
    Pick best{CUDART_INF_F, 0};

    if constexpr (Fixed3x3) {
        const float* base =
            x + int64_t(n) * kCin * plane + int64_t(oy) * g.iw + ox;
        for (int oc = 0; oc < 64; ++oc) {
            const float* image = base;
            const float* filter = w + oc * kCin * kTaps;
            float sum = 0.0f;
            #pragma unroll 1
            for (int ic = 0; ic < kCin; ++ic) {
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        sum = __fmaf_rn(
                            image[int64_t(r) * g.iw + s],
                            filter[3 * r + s], sum);
                    }
                }
                image += plane;
                filter += kTaps;
            }
            best = update(best, __fadd_rn(sum, bias[oc]), oc);
        }
    } else {
        const int cin = g.ci / g.groups;
        const int cout = g.co / g.groups;
        const int64_t filter_plane = int64_t(g.kh) * g.kw;
        const int64_t y0 = int64_t(oy) * g.sy - g.py;
        const int64_t x0 = int64_t(ox) * g.sx - g.px;

        for (int oc = 0; oc < g.co; ++oc) {
            const int cbase = (oc / cout) * cin;
            const float* image = x + (int64_t(n) * g.ci + cbase) * plane;
            const float* filter = w + int64_t(oc) * cin * filter_plane;
            float sum = 0.0f;
            for (int ic = 0; ic < cin; ++ic) {
                for (int r = 0; r < g.kh; ++r) {
                    const int64_t iy = y0 + int64_t(r) * g.dy;
                    if (iy < 0 || iy >= g.ih) continue;
                    const float* row = image + iy * g.iw;
                    const float* frow = filter + int64_t(r) * g.kw;
                    for (int s = 0; s < g.kw; ++s) {
                        const int64_t ix = x0 + int64_t(s) * g.dx;
                        if (ix >= 0 && ix < g.iw) {
                            sum = __fmaf_rn(row[ix], frow[s], sum);
                        }
                    }
                }
                image += plane;
                filter += filter_plane;
            }
            best = update(best, __fadd_rn(sum, bias[oc]), oc);
        }
    }
    return best;
}

template <bool Save>
__global__ void spatial_fp32(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t count = int64_t(g.n) * plane;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int n = int(i / plane);
        const int64_t s = i - int64_t(n) * plane;
        const int oy = int(s / g.ow);
        const int ox = int(s - int64_t(oy) * g.ow);
        write_pick<Save>(
            spatial_pick<false>(x, w, bias, g, n, oy, ox),
            i, out, first, winners);
    }
}

struct SplitPair {
    unsigned hi, lo;
};

__device__ __forceinline__ bool split_ok(float x) {
    return fabsf(x) <= 128.0f;
}

__device__ __forceinline__ unsigned half2_bits(__half2 x) {
    const __half2_raw raw = x;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ SplitPair split_pair(float a, float b) {
    const float sa = __fmul_rn(a, 0x1p8f);
    const float sb = __fmul_rn(b, 0x1p8f);
    const __half2 hi = __floats2half2_rn(sa, sb);
    const float2 h = __half22float2(hi);
    const __half2 lo = __floats2half2_rn(
        __fmul_rn(__fsub_rn(sa, h.x), 0x1p12f),
        __fmul_rn(__fsub_rn(sb, h.y), 0x1p12f));
    return {half2_bits(hi), half2_bits(lo)};
}

__global__ void pack_split16(
    const float* __restrict__ w, uint4* __restrict__ packed,
    int* __restrict__ bad_weights) {
    int bad = 0;
    for (int i = threadIdx.x; i < kPacked; i += blockDim.x) {
        const int lane = i & 31;
        const int oc = ((i >> 5) & 7) * 8 + (lane >> 2);
        const int ic = 2 * (lane & 3);
        const int tap = i >> 8;
        const float* f = w + (oc * kCin + ic) * kTaps + tap;
        const float a = f[0];
        const float b = f[kTaps];
        const float c = f[8 * kTaps];
        const float d = f[9 * kTaps];
        bad |= !split_ok(a) | !split_ok(b) | !split_ok(c) | !split_ok(d);
        const SplitPair low_k = split_pair(a, b);
        const SplitPair high_k = split_pair(c, d);
        packed[i] = make_uint4(low_k.hi, high_k.hi, low_k.lo, high_k.lo);
    }
    const int any_bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) *bad_weights = any_bad;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

template <bool CheckBounds>
__device__ __forceinline__ void stage_pair(
    const float* xn, int64_t plane, const Geometry& g,
    int pair, int iy, int ix, int dst,
    unsigned* sh_hi, unsigned* sh_lo, int& bad) {
    float a = 0.0f, b = 0.0f;
    if (!CheckBounds || (iy < g.ih && ix < g.iw)) {
        const int64_t src = int64_t(2 * pair) * plane + int64_t(iy) * g.iw + ix;
        a = xn[src];
        b = xn[src + plane];
    }
    bad |= !split_ok(a) | !split_ok(b);
    const SplitPair p = split_pair(a, b);
    sh_hi[dst] = p.hi;
    sh_lo[dst] = p.lo;
}

template <bool CheckBounds>
__device__ __forceinline__ void stage_tile(
    const float* xn, int64_t plane, const Geometry& g,
    int by, int bx, unsigned* sh_hi, unsigned* sh_lo, int& bad) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dx = lane & 15;

    // Keep the original thread mapping for coalesced global reads.
    const int pair = (warp >> 1) * 4 + (warp & 1) + 2 * (lane >> 4);
    #pragma unroll 2
    for (int dy = 0; dy < kInputRows; ++dy) {
        const int dst = stage_word(dy, dx, pair);
        stage_pair<CheckBounds>(
            xn, plane, g, pair, by + dy, bx + dx, dst, sh_hi, sh_lo, bad);
    }

    #pragma unroll
    for (int t = tid; t < kInputRows * kPairs * 2; t += kThreads) {
        const int line = t >> 1;
        const int hx = kTileX + (t & 1);
        const int dst = stage_word(line >> 3, hx, line & 7);
        stage_pair<CheckBounds>(
            xn, plane, g, line & 7, by + (line >> 3), bx + hx,
            dst, sh_hi, sh_lo, bad);
    }
}

struct Frag {
    unsigned r0, r1, r2, r3;
};

__device__ __forceinline__ Frag load_frag(const unsigned* p) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    Frag f;
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(f.r0), "=r"(f.r1), "=r"(f.r2), "=r"(f.r3)
        : "r"(addr)
        : "memory");
    return f;
}

__device__ __forceinline__ void mma16(
    float (&d)[4], const Frag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float finish(float hi, float cross, float bias) {
    const float sum = __fmaf_rn(cross, 0x1p-12f, hi);
    return __fmaf_rn(sum, 0x1p-16f, bias);
}

__device__ __forceinline__ void update_row(
    Pick& p, Pick& q, const float (&hi)[4], const float (&cross)[4],
    float b0, float b1, int c) {
    p = update(p, finish(hi[0], cross[0], b0), c);
    p = update(p, finish(hi[1], cross[1], b1), c + 1);
    q = update(q, finish(hi[2], cross[2], b0), c);
    q = update(q, finish(hi[3], cross[3], b1), c + 1);
}

template <int P>
__device__ __forceinline__ void accumulate_panel(
    const unsigned* sh_hi, const unsigned* sh_lo,
    const uint4* packed, const float* bias,
    int warp, int lane, int sub, int panel,
    Pick& p0, Pick& q0, Pick& p1, Pick& q1) {
    // Only this panel's 16*P FP32 accumulators are live.
    float hi0[P][4] = {};
    float hi1[P][4] = {};
    float cross0[P][4] = {};
    float cross1[P][4] = {};

    const uint4* bbase = packed + panel * 32 + lane;
    constexpr int second_row = kWarps * kRowWords;

    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        const uint4* brow = bbase + r * 3 * kNTiles * 32;

        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            // The four eight-lane groups provide row addresses for
            // (M0,K0), (M8,K0), (M0,K8), and (M8,K8), in MMA A-register order.
            // Each address starts a 16-byte segment, even at halo taps.
            const int a = stage_word(warp + r, (lane & 15) + s, (lane >> 4) * 4);
            const Frag h0 = load_frag(sh_hi + a);
            const Frag h1 = load_frag(sh_hi + a + second_row);
            const Frag l0 = load_frag(sh_lo + a);
            const Frag l1 = load_frag(sh_lo + a + second_row);

            #pragma unroll
            for (int j = 0; j < P; ++j) {
                const uint4 b = __ldg(brow + (s * kNTiles + j) * 32);
                mma16(hi0[j], h0, b.x, b.y);
                mma16(hi1[j], h1, b.x, b.y);
                mma16(cross0[j], h0, b.z, b.w);
                mma16(cross1[j], h1, b.z, b.w);
                mma16(cross0[j], l0, b.x, b.y);
                mma16(cross1[j], l1, b.x, b.y);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < P; ++j) {
        const int c = (panel + j) * 8 + 2 * sub;
        const float b0 = bias[c];
        const float b1 = bias[c + 1];
        update_row(p0, q0, hi0[j], cross0[j], b0, b1, c);
        update_row(p1, q1, hi1[j], cross1[j], b0, b1, c);
    }
}

#endif

template <bool Save>
__global__ __launch_bounds__(kThreads, 4) void tensor_split16(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, const uint4* __restrict__ packed,
    const int* __restrict__ bad_weights, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned sh_hi[kStageWords];
    __shared__ __align__(16) unsigned sh_lo[kStageWords];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int n = blockIdx.z;
    const int by = int(blockIdx.y) * kTileY;
    const int bx = int(blockIdx.x) * kTileX;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const float* xn = x + int64_t(n) * kCin * plane;

    int bad = (tid == 0) ? __ldg(bad_weights) : 0;
    if (by + kInputRows <= g.ih && bx + kTileX + 1 < g.iw) {
        stage_tile<false>(xn, plane, g, by, bx, sh_hi, sh_lo, bad);
    } else {
        stage_tile<true>(xn, plane, g, by, bx, sh_hi, sh_lo, bad);
    }

    if (__syncthreads_or(bad)) {
        const int oy = by + (tid >> 4);
        const int ox = bx + (tid & 15);
        if (oy < g.oh && ox < g.ow) {
            const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
            write_pick<Save>(
                spatial_pick<true>(x, w, bias, g, n, oy, ox),
                i, out, first, winners);
        }
        return;
    }

    const int oy0 = by + warp;
    const int oy1 = oy0 + kWarps;
    if (oy0 >= g.oh) return;  // Warp-uniform; all lanes reach each ldmatrix.

    const int c0 = 2 * sub;
    Pick p0{CUDART_INF_F, c0}, q0{CUDART_INF_F, c0};
    Pick p1{CUDART_INF_F, c0}, q1{CUDART_INF_F, c0};

    #pragma unroll 1
    for (int panel = 0; panel < 6; panel += 3) {
        accumulate_panel<3>(
            sh_hi, sh_lo, packed, bias, warp, lane, sub, panel,
            p0, q0, p1, q1);
    }
    accumulate_panel<2>(
        sh_hi, sh_lo, packed, bias, warp, lane, sub, 6,
        p0, q0, p1, q1);

    p0 = quad_min(p0);
    q0 = quad_min(q0);
    p1 = quad_min(p1);
    q1 = quad_min(q1);

    if (sub == 0) {
        const int ox = bx + quad;
        const int64_t i0 = (int64_t(n) * g.oh + oy0) * g.ow + ox;
        if (ox < g.ow) write_pick<Save>(p0, i0, out, first, winners);
        if (ox + 8 < g.ow) write_pick<Save>(q0, i0 + 8, out, first, winners);
        if (oy1 < g.oh) {
            const int64_t i1 = i0 + int64_t(kWarps) * g.ow;
            if (ox < g.ow) write_pick<Save>(p1, i1, out, first, winners);
            if (ox + 8 < g.ow) write_pick<Save>(q1, i1 + 8, out, first, winners);
        }
    }
#endif
}

template <bool Save>
void launch(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
    at::Tensor& out, at::Tensor& first, at::Tensor& winners,
    Geometry g, bool tiled, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = w.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    if (tiled) {
        auto storage = at::empty({4 * kPacked + 1}, x.options().dtype(at::kInt));
        int* base = storage.data_ptr<int>();
        auto* packed = reinterpret_cast<uint4*>(base);
        int* bad_weights = base + 4 * kPacked;
        pack_split16<<<1, 256, 0, stream>>>(wp, packed, bad_weights);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid(
            (g.ow + kTileX - 1) / kTileX,
            (g.oh + kTileY - 1) / kTileY,
            g.n);
        tensor_split16<Save><<<grid, kThreads, 0, stream>>>(
            xp, wp, bp, packed, bad_weights, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(
            (out.numel() - 1) / kThreads + 1, 65535));
        spatial_fp32<Save><<<blocks, kThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

std::vector<at::Tensor> conv_min_split16(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups, bool save) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() &&
                bias.device() == x.device(), "expected tensors on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "expected two spatial parameters per argument");

    constexpr int imax = std::numeric_limits<int>::max();
    for (auto d : x.sizes()) TORCH_CHECK(d <= imax, "input dimension too large");
    for (auto d : weight.sizes()) TORCH_CHECK(d <= imax, "weight dimension too large");
    for (int i = 0; i < 2; ++i) {
        TORCH_CHECK(stride[i] > 0 && stride[i] <= imax &&
                    padding[i] >= 0 && padding[i] <= imax &&
                    dilation[i] > 0 && dilation[i] <= imax,
                    "invalid convolution geometry");
    }
    TORCH_CHECK(groups > 0 && groups <= imax && x.size(1) > 0 &&
                weight.size(0) > 0 && x.size(1) == weight.size(1) * groups &&
                weight.size(0) % groups == 0 && bias.size(0) == weight.size(0),
                "invalid convolution channels");
    TORCH_CHECK(x.size(2) > 0 && x.size(3) > 0 &&
                weight.size(2) > 0 && weight.size(3) > 0,
                "empty spatial dimension");

    const int64_t nh =
        x.size(2) + 2 * padding[0] - dilation[0] * (weight.size(2) - 1) - 1;
    const int64_t nw =
        x.size(3) + 2 * padding[1] - dilation[1] * (weight.size(3) - 1) - 1;
    TORCH_CHECK(nh >= 0 && nw >= 0, "kernel exceeds padded input");
    const int64_t oh = nh / stride[0] + 1;
    const int64_t ow = nw / stride[1] + 1;
    TORCH_CHECK(oh <= imax && ow <= imax, "output dimension too large");

    const Geometry g{
        int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3)),
        int(weight.size(0)), int(weight.size(2)), int(weight.size(3)),
        int(oh), int(ow), int(stride[0]), int(stride[1]),
        int(padding[0]), int(padding[1]), int(dilation[0]), int(dilation[1]),
        int(groups)
    };

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {x.size(0), int64_t(1), oh, ow};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const bool tiled =
            g.ci == 16 && g.co == 64 && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && g.oh <= kTileY * 65535 &&
            g.ow <= imax - kTileX &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;

        const auto xc = x.contiguous();
        const auto wc = weight.contiguous();
        const auto bc = bias.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        if (save) {
            launch<true>(xc, wc, bc, out, first, winners, g, tiled, stream);
        } else {
            launch<false>(xc, wc, bc, out, first, winners, g, tiled, stream);
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""

_report_ptxas = os.environ.get("CONV_MIN_PTXAS_REPORT") == "1"
_ext = load_inline(
    name="fused_conv_min_split16_a100_panel332_ldmatrix_v1",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_split16"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _report_ptxas else []),
    verbose=_report_ptxas,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winners = _ext.conv_min_split16(
            x, weight, bias, stride, padding, dilation, groups, True
        )
        ctx.save_for_backward(x, weight, out, first, winners)
        ctx.geometry = (stride, padding, dilation, groups)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, out, first, winners = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.geometry
        need_x, need_w, need_b = ctx.needs_input_grad[:3]

        grad = torch.ops.aten.tanh_backward.default(grad_out, out)
        grad = torch.ops.aten.tanh_backward.default(grad, first)
        grad_conv = grad.new_zeros(
            (x.shape[0], weight.shape[0], out.shape[2], out.shape[3])
        )
        grad_conv.scatter_(1, winners.to(torch.int64), grad)

        grad_bias = grad_conv.sum(dim=(0, 2, 3)) if need_b else None
        grad_x = grad_weight = None
        if need_x or need_w:
            grad_x, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_conv,
                x,
                weight,
                None,
                stride,
                padding,
                dilation,
                False,
                (0, 0),
                groups,
                (need_x, need_w, False),
            )
        return grad_x, grad_weight, grad_bias, None, None, None, None


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        c = self.conv
        args = (x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)
        if torch.is_grad_enabled() and (
            x.requires_grad or c.weight.requires_grad or c.bias.requires_grad
        ):
            return _ConvMinTanh.apply(*args)
        return _ext.conv_min_split16(*args, False)[0]


if __name__ == "__main__":
    # A100 validation and timing:
    # TORCH_CUDA_ARCH_LIST=8.0 CONV_MIN_PTXAS_REPORT=1 \
    #   python optimized.py --baseline /path/to/original.py
    # Check tensor_split16 register and spill counts in the ptxas report.
    # Run cuobjdump --dump-sass on the optimized extension to inspect LDSM.
    # A100 parity and timing have not been measured here.
    import argparse
    import importlib.util
    import statistics

    from torch.profiler import ProfilerActivity, profile

    def check_case(model, x):
        x.requires_grad_(True)
        c = model.conv
        ref_min, ref_winners = c(x).min(dim=1, keepdim=True)
        ref_first = ref_min.tanh()
        ref = ref_first.tanh()
        actual = model(x)

        with torch.no_grad():
            _, first, winners = _ext.conv_min_split16(
                x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups, True
            )
            torch.testing.assert_close(winners.to(torch.int64), ref_winners)
            torch.testing.assert_close(
                first, ref_first, rtol=1e-5, atol=2e-6, equal_nan=True
            )
            torch.testing.assert_close(
                model(x), ref, rtol=1e-5, atol=2e-6, equal_nan=True
            )
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=2e-6, equal_nan=True)

        grad = torch.randn_like(ref)
        params = (x, c.weight, c.bias)
        actual_grads = torch.autograd.grad(actual, params, grad)
        ref_grads = torch.autograd.grad(ref, params, grad)
        for got, expected in zip(actual_grads, ref_grads):
            torch.testing.assert_close(
                got, expected, rtol=2e-5, atol=5e-6, equal_nan=True
            )

    @torch.inference_mode()
    def check_bitwise(model, baseline_ext, x):
        c = model.conv
        args = (x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)
        got = _ext.conv_min_split16(*args, True)
        expected = baseline_ext.conv_min_split16(*args, True)
        for name, a, b in zip(("output", "first tanh", "winners"), got, expected):
            if not torch.equal(a.view(torch.int32), b.view(torch.int32)):
                raise AssertionError(f"Bitwise baseline mismatch: {name}, {tuple(x.shape)}")
        if not torch.equal(model(x).view(torch.int32), expected[0].view(torch.int32)):
            raise AssertionError(f"Inference baseline mismatch: {tuple(x.shape)}")

    def validate(model, baseline_ext):
        with torch.backends.cudnn.flags(allow_tf32=False):
            for ih, iw in ((6, 34), (7, 23), (10, 34), (11, 23), (3, 3)):
                x = torch.rand(2, 16, ih, iw, device="cuda")
                check_case(model, x)
                if baseline_ext is not None:
                    check_bitwise(model, baseline_ext, x)

            special = ModelNew(16, 64, 3).cuda().eval()
            c = special.conv
            with torch.no_grad():
                c.weight.zero_()
                c.bias.fill_(0.125)
                c.bias[[5, 6, 28, 55]] = -0.125
            check_case(special, torch.zeros(1, 16, 7, 23, device="cuda"))

            with torch.no_grad():
                c.bias[[30, 60]] = float("nan")
            check_case(special, torch.zeros(1, 16, 7, 23, device="cuda"))

            with torch.no_grad():
                c.bias.fill_(0.125)
                c.weight[17, 0, 0, 0] = -(2.0 ** -10)
            x = torch.zeros(1, 16, 7, 23, device="cuda")
            x[0, 0, 0, 0] = 256.0
            check_case(special, x)

            with torch.no_grad():
                c.weight[40, 1, 0, 0] = 256.0
            check_case(special, torch.zeros(1, 16, 7, 23, device="cuda"))

            with torch.no_grad():
                c.weight[40, 1, 0, 0] = 0.0
            x = torch.zeros(1, 16, 3, 3, device="cuda")
            x[0, 0, 0, 0] = float("nan")
            check_case(special, x)

    @torch.inference_mode()
    def benchmark(model, x):
        for _ in range(12):
            model(x)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        forward_ms = []
        for _ in range(5):
            start.record()
            for _ in range(30):
                model(x)
            stop.record()
            stop.synchronize()
            forward_ms.append(start.elapsed_time(stop) / 30)

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(12):
                model(x)
            torch.cuda.synchronize()
        kernel_us = [
            e.time_range.elapsed_us()
            for e in p.events()
            if e.device_type.name == "CUDA" and "tensor_split16" in e.name
        ]
        if len(kernel_us) != 12:
            raise RuntimeError(f"Expected 12 tensor_split16 launches, found {len(kernel_us)}")
        return statistics.median(forward_ms), statistics.median(kernel_us) / 1000

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", help="Optional path to the unmodified Python file")
    parser.add_argument("--timing-only", action="store_true", help="Skip parity tests")
    cli = parser.parse_args()

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()

    baseline_module = None
    if cli.baseline:
        spec = importlib.util.spec_from_file_location("_baseline_conv_min", cli.baseline)
        baseline_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline_module)

    baseline_ext = baseline_module._ext if baseline_module is not None else None
    if not cli.timing_only:
        validate(model, baseline_ext)

    x = torch.rand(128, 16, 256, 256, device="cuda")
    if not cli.timing_only:
        with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
            expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
            torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
            del expected
        print("Output, saved winners, and gradient checks passed.")
        if baseline_ext is not None:
            check_bitwise(model, baseline_ext, x)
            print("Bitwise baseline comparison passed.")

    if baseline_module is not None:
        baseline = baseline_module.ModelNew(16, 64, 3).cuda().eval()
        baseline.load_state_dict(model.state_dict())
        base_forward_ms, base_kernel_ms = benchmark(baseline, x)
        print(f"Baseline: forward {base_forward_ms:.3f} ms; kernel {base_kernel_ms:.3f} ms")

    forward_ms, kernel_ms = benchmark(model, x)
    print(f"LDSM 3+3+2: forward {forward_ms:.3f} ms; kernel {kernel_ms:.3f} ms")
    if baseline_module is not None:
        print(
            f"Speedup: forward {base_forward_ms / forward_ms:.3f}x; "
            f"kernel {base_kernel_ms / kernel_ms:.3f}x"
        )
