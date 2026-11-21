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
constexpr int kRowsPerWarp = 3;
constexpr int kTileY = kWarps * kRowsPerWarp;
constexpr int kInputRows = kTileY + 2;
constexpr int kCin = 16;
constexpr int kPairs = kCin / 2;
constexpr int kTaps = 9;
constexpr int kNTiles = 8;
constexpr int kPanel = 2;
constexpr int kPacked = kTaps * kNTiles * 32;

// One uint4 per (input row, channel pair, logical column).
// Record q contains {hi(q), lo(q), hi(q+8), lo(q+8)}.
constexpr int kRecordsPerPair = 10;
constexpr int kRowRecords = kPairs * kRecordsPerPair;
constexpr int kStageRecords = kInputRows * kRowRecords;
constexpr int kRecordBytes = sizeof(uint4);
constexpr int kHalfRecordBytes = kRecordBytes / 2;
constexpr int kPairBytes = kRecordsPerPair * kRecordBytes;
constexpr int kRowBytes = kRowRecords * kRecordBytes;
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
static_assert(kStageRecords * kRecordBytes == 17920);

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update(Pick p, float v, int c) {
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

template <int ByteOffset = 0>
__device__ __forceinline__ void store_half_record(
    unsigned address, SplitPair p) {
    asm volatile(
        "st.shared.v2.b32 [%0 + %3], {%1, %2};"
        :
        : "r"(address), "r"(p.hi), "r"(p.lo), "n"(ByteOffset)
        : "memory");
}

template <bool CheckBounds>
__device__ __forceinline__ SplitPair stage_pair(
    const float* xn, int64_t plane, const Geometry& g,
    int pair, int iy, int ix, int& bad) {
    float a = 0.0f, b = 0.0f;
    if (!CheckBounds || (iy < g.ih && ix < g.iw)) {
        const int64_t src = int64_t(2 * pair) * plane + int64_t(iy) * g.iw + ix;
        a = xn[src];
        b = xn[src + plane];
    }
    bad |= !split_ok(a) | !split_ok(b);
    return split_pair(a, b);
}

template <bool CheckBounds>
__device__ __forceinline__ void stage_tile(
    const float* xn, int64_t plane, const Geometry& g,
    int by, int bx, unsigned shared_base, int& bad) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dx = lane & 15;

    const int pair = (warp >> 1) * 4 + (warp & 1) + 2 * (lane >> 4);
    const unsigned main_dst = shared_base + pair * kPairBytes +
        (dx & 7) * kRecordBytes + (dx >> 3) * kHalfRecordBytes;
    const bool duplicate = (dx == 8 || dx == 9);

    #pragma unroll 2
    for (int dy = 0; dy < kInputRows; ++dy) {
        const SplitPair p = stage_pair<CheckBounds>(
            xn, plane, g, pair, by + dy, bx + dx, bad);
        const unsigned dst = main_dst + dy * kRowBytes;
        store_half_record(dst, p);
        // Columns 8 and 9 also start records 8 and 9. Reuse the
        // converted bits, and write only the left half of each record.
        if (duplicate) {
            store_half_record<8 * kRecordBytes - kHalfRecordBytes>(dst, p);
        }
    }

    #pragma unroll
    for (int t = tid; t < kInputRows * kPairs * 2; t += kThreads) {
        const int line = t >> 1;
        const int hx = kTileX + (t & 1);
        const SplitPair p = stage_pair<CheckBounds>(
            xn, plane, g, line & 7, by + (line >> 3), bx + hx, bad);
        const unsigned dst = shared_base + line * kPairBytes +
            (8 + (t & 1)) * kRecordBytes + kHalfRecordBytes;
        store_half_record(dst, p);
    }
}

struct Frag {
    unsigned r0, r1, r2, r3;
};

struct SplitFrag {
    Frag hi, lo;
};

template <int ByteOffset>
__device__ __forceinline__ uint4 load_record(unsigned address) {
    uint4 v;
    asm volatile(
        "ld.shared.v4.b32 {%0, %1, %2, %3}, [%4 + %5];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(address), "n"(ByteOffset)
        : "memory");
    return v;
}

__device__ __forceinline__ SplitFrag load_split_frag(unsigned address) {
    // In an eight-lane transaction, the two adjacent quads and four
    // sub values select distinct record indices modulo eight.
    const uint4 a = load_record<0>(address);
    const uint4 b = load_record<4 * kPairBytes>(address);
    return {{a.x, a.z, b.x, b.z}, {a.y, a.w, b.y, b.w}};
}

__device__ __forceinline__ void mma16(
    float (&d)[4], const Frag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b0), "r"(b1));
}

using Accumulators = float[kRowsPerWarp][kPanel][4];

template <int Row>
__device__ __forceinline__ void accumulate_row(
    const SplitFrag& a, const uint4 (&b)[kPanel],
    Accumulators& hi, Accumulators& cross) {
    #pragma unroll
    for (int j = 0; j < kPanel; ++j) {
        mma16(hi[Row][j], a.hi, b[j].x, b[j].y);
        mma16(cross[Row][j], a.hi, b[j].z, b[j].w);
        mma16(cross[Row][j], a.lo, b[j].x, b[j].y);
    }
}

template <int R>
__device__ __forceinline__ void filter_row(
    unsigned shared_base, const uint4* packed, int arow, int panel, int lane,
    SplitFrag (&carry0)[3], SplitFrag (&carry1)[3],
    Accumulators& hi, Accumulators& cross) {
    const uint4* brow = packed + ((R * 3 * kNTiles + panel) * 32 + lane);

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        uint4 b[kPanel];
        #pragma unroll
        for (int j = 0; j < kPanel; ++j) {
            b[j] = __ldg(brow + (s * kNTiles + j) * 32);
        }

        const unsigned a = shared_base +
            (arow + R * kRowRecords + s) * kRecordBytes;
        if constexpr (R == 0) {
            accumulate_row<0>(load_split_frag(a), b, hi, cross);
            carry0[s] = load_split_frag(a + kRowBytes);
            accumulate_row<1>(carry0[s], b, hi, cross);
        } else if constexpr (R == 1) {
            accumulate_row<0>(carry0[s], b, hi, cross);
            accumulate_row<1>(carry1[s], b, hi, cross);
        } else {
            accumulate_row<0>(carry1[s], b, hi, cross);
            accumulate_row<1>(carry0[s], b, hi, cross);
        }

        const SplitFrag tail = load_split_frag(a + 2 * kRowBytes);
        accumulate_row<2>(tail, b, hi, cross);
        if constexpr (R == 0) {
            carry1[s] = tail;
        } else if constexpr (R == 1) {
            carry0[s] = tail;
        }
    }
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

#endif

template <bool Save>
__global__ __launch_bounds__(kThreads, 4) void tensor_split16(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, const uint4* __restrict__ packed,
    const int* __restrict__ bad_weights, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sh[kStageRecords];
    const unsigned shared_base =
        static_cast<unsigned>(__cvta_generic_to_shared(sh));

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
        stage_tile<false>(xn, plane, g, by, bx, shared_base, bad);
    } else {
        stage_tile<true>(xn, plane, g, by, bx, shared_base, bad);
    }

    if (__syncthreads_or(bad)) {
        for (int site = tid; site < kTileY * kTileX; site += kThreads) {
            const int oy = by + site / kTileX;
            const int ox = bx + site % kTileX;
            if (oy < g.oh && ox < g.ow) {
                const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
                write_pick<Save>(
                    spatial_pick<true>(x, w, bias, g, n, oy, ox),
                    i, out, first, winners);
            }
        }
        return;
    }

    const int warp_row = warp * kRowsPerWarp;
    const int oy0 = by + warp_row;
    if (oy0 >= g.oh) return;

    const int arow = warp_row * kRowRecords + sub * kRecordsPerPair + quad;
    const int c0 = 2 * sub;
    Pick left[kRowsPerWarp], right[kRowsPerWarp];
    #pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
        left[row] = Pick{CUDART_INF_F, c0};
        right[row] = Pick{CUDART_INF_F, c0};
    }

    #pragma unroll 1
    for (int panel = 0; panel < kNTiles; panel += kPanel) {
        Accumulators hi = {};
        Accumulators cross = {};
        SplitFrag carry0[3], carry1[3];

        filter_row<0>(shared_base, packed, arow, panel, lane, carry0, carry1,
                      hi, cross);
        filter_row<1>(shared_base, packed, arow, panel, lane, carry0, carry1,
                      hi, cross);
        filter_row<2>(shared_base, packed, arow, panel, lane, carry0, carry1,
                      hi, cross);

        #pragma unroll
        for (int j = 0; j < kPanel; ++j) {
            const int c = (panel + j) * 8 + c0;
            const float b0 = bias[c];
            const float b1 = bias[c + 1];
            #pragma unroll
            for (int row = 0; row < kRowsPerWarp; ++row) {
                update_row(left[row], right[row], hi[row][j], cross[row][j],
                           b0, b1, c);
            }
        }
    }

    const int ox = bx + quad;
    #pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
        const Pick p = quad_min(left[row]);
        const Pick q = quad_min(right[row]);
        const int oy = oy0 + row;
        if (sub == 0 && oy < g.oh) {
            const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
            if (ox < g.ow) write_pick<Save>(p, i, out, first, winners);
            if (ox + 8 < g.ow) write_pick<Save>(q, i + 8, out, first, winners);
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
    name="fused_conv_min_split16_a100_shared_v4_v1",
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
    # CONV_MIN_PTXAS_REPORT=1 python optimized.py --original original.py
    # On a fresh build, inspect ptxas results for both Save variants.
    # Use cuobjdump --dump-sass on _ext.__file__ to check for LDS.128.
    import argparse
    import importlib.util

    from torch.profiler import ProfilerActivity, profile

    parser = argparse.ArgumentParser()
    parser.add_argument("--original", help="Original Python file for A/B comparison")
    options = parser.parse_args()

    def conv_args(x, c):
        return (x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)

    def assert_same_bits(a, b):
        torch.testing.assert_close(
            a.view(torch.int32), b.view(torch.int32), rtol=0, atol=0
        )

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    c = model.conv
    normal_weight = c.weight.detach().clone()

    original_module = original_model = None
    if options.original:
        spec = importlib.util.spec_from_file_location("conv_min_original", options.original)
        original_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original_module)
        original_model = original_module.ModelNew(16, 64, 3).cuda().eval()

    cases = [
        (3, 3, None),
        (6, 34, None),
        (7, 23, None),
        (10, 34, None),
        (11, 23, None),
        (14, 34, None),
        (15, 35, None),
        (25, 23, None),
        (15, 35, "input"),
        (15, 35, "weight"),
    ]
    with torch.backends.cudnn.flags(allow_tf32=False):
        for ih, iw, exceptional in cases:
            with torch.no_grad():
                c.weight.copy_(normal_weight)
                if exceptional == "weight":
                    c.weight[7, 15, 2, 2] = 129.0
                if original_model is not None:
                    original_model.load_state_dict(model.state_dict())
                x = torch.rand(2, 16, ih, iw, device="cuda")
                if exceptional == "input":
                    x[0, 0, 11, 1] = 129.0
            x.requires_grad_()

            actual = model(x)
            with torch.no_grad():
                saved_out, first, winners = _ext.conv_min_split16(
                    *conv_args(x, c), True
                )
                infer_out = model(x)
            assert_same_bits(saved_out, actual)
            assert_same_bits(infer_out, actual)

            params = (x, c.weight, c.bias)
            if original_model is None:
                minimum, expected_winners = c(x).min(dim=1, keepdim=True)
                expected_first = minimum.tanh()
                expected = expected_first.tanh()
                ref_params = params
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
                torch.testing.assert_close(first, expected_first, rtol=1e-5, atol=2e-6)
            else:
                ref_conv = original_model.conv
                expected = original_model(x)
                ref_params = (x, ref_conv.weight, ref_conv.bias)
                with torch.no_grad():
                    _, expected_first, expected_winners = (
                        original_module._ext.conv_min_split16(
                            *conv_args(x, ref_conv), True
                        )
                    )
                    assert_same_bits(infer_out, original_model(x))
                assert_same_bits(actual, expected)
                assert_same_bits(first, expected_first)

            torch.testing.assert_close(
                winners, expected_winners.to(winners.dtype), rtol=0, atol=0
            )
            grad = torch.randn_like(actual)
            actual_grads = torch.autograd.grad(actual, params, grad)
            expected_grads = torch.autograd.grad(expected, ref_params, grad)
            for a, b in zip(actual_grads, expected_grads):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-6)

    def benchmark(label, module, x):
        for _ in range(8):
            module(x)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            module(x)
        stop.record()
        stop.synchronize()
        print(f"{label} whole forward: {start.elapsed_time(stop) / 30:.3f} ms")

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                module(x)
            torch.cuda.synchronize()
        times = [
            event.time_range.elapsed_us()
            for event in prof.events()
            if event.device_type.name == "CUDA" and "tensor_split16" in event.name
        ]
        if len(times) != 10:
            raise RuntimeError(f"Expected 10 tensor_split16 launches, found {len(times)}")
        print(f"{label} tensor_split16<false>: {sum(times) / (1000 * len(times)):.3f} ms")

    with torch.inference_mode():
        c.weight.copy_(normal_weight)
        x = torch.rand(128, 16, 256, 256, device="cuda")
        if original_model is None:
            with torch.backends.cudnn.flags(allow_tf32=False):
                expected = c(x).min(dim=1, keepdim=True).values.tanh().tanh()
            torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
            del expected
        else:
            original_model.load_state_dict(model.state_dict())
            assert_same_bits(model(x), original_model(x))
            benchmark("Original", original_model, x)

        benchmark("Vectorized", model, x)
