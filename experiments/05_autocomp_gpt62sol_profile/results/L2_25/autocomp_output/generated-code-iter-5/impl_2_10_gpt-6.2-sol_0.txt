import os

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> fused_conv_min_forward(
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
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kDirectThreads = 128;
constexpr int kDirectWarps = kDirectThreads / 32;

constexpr int kThreads = 256;
constexpr int kTile = 8;
constexpr int kPatch = kTile + 2;
constexpr int kCin = 16;
constexpr int kCout = 64;
constexpr int kInputBlocks = kCin / 8;
constexpr int kOutputBlocks = kCout / 8;
constexpr int kCoords = 16;
constexpr int kCoordStride = 2 * kCin * 8;
constexpr int kRawPitch = 12;
constexpr int kRawChannelStride = kPatch * kRawPitch + 1;
constexpr int kPacked = kCoords * kInputBlocks * kOutputBlocks * 32;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update_pick(Pick p, float value, int channel) {
    return (!(value >= p.value) && !isnan(p.value))
        ? Pick{value, channel} : p;
}

__device__ __forceinline__ Pick merge_pick(Pick a, Pick b) {
    const bool an = isnan(a.value);
    const bool bn = isnan(b.value);
    const bool take = (bn && !an) || (b.value < a.value) ||
        (((an && bn) || b.value == a.value) && b.channel < a.channel);
    return take ? b : a;
}

template <int Width>
__device__ __forceinline__ Pick warp_min(Pick p) {
    #pragma unroll
    for (int d = Width / 2; d > 0; d /= 2) {
        const Pick q{
            __shfl_down_sync(0xffffffffu, p.value, d, Width),
            __shfl_down_sync(0xffffffffu, p.channel, d, Width)
        };
        p = merge_pick(p, q);
    }
    return p;
}

template <bool Save>
__device__ __forceinline__ void store_result(
    Pick p, int64_t i, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winners[i] = p.channel;
    }
}

__device__ __forceinline__ float conv_one(
    const float* x, const float* w, const Geometry& g,
    int n, int oy, int ox, int oc) {
    const int cin = g.ci / g.groups;
    const int cbase = (oc / (g.co / g.groups)) * cin;
    const float* filter = w + int64_t(oc) * cin * g.kh * g.kw;
    const int64_t y0 = int64_t(oy) * g.sy - g.py;
    const int64_t x0 = int64_t(ox) * g.sx - g.px;
    float sum = 0.0f;

    for (int ic = 0; ic < cin; ++ic) {
        const float* image = x + (int64_t(n) * g.ci + cbase + ic) * g.ih * g.iw;
        const float* kernel = filter + int64_t(ic) * g.kh * g.kw;
        for (int r = 0; r < g.kh; ++r) {
            const int64_t iy = y0 + int64_t(r) * g.dy;
            if (iy < 0 || iy >= g.ih) continue;
            const float* row = image + iy * g.iw;
            for (int s = 0; s < g.kw; ++s) {
                const int64_t ix = x0 + int64_t(s) * g.dx;
                if (ix >= 0 && ix < g.iw) {
                    sum = __fmaf_rn(row[ix], kernel[int64_t(r) * g.kw + s], sum);
                }
            }
        }
    }
    return sum;
}

// Unchanged direct path for geometries outside the Winograd specialization.
template <bool Save>
__global__ void general_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners, Geometry g) {
    const int lane = threadIdx.x & 31;
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t sites = int64_t(g.n) * plane;
    for (int64_t i = int64_t(blockIdx.x) * kDirectWarps + threadIdx.x / 32;
         i < sites; i += int64_t(gridDim.x) * kDirectWarps) {
        const int n = i / plane;
        const int64_t s = i - int64_t(n) * plane;
        const int oy = s / g.ow;
        const int ox = s - int64_t(oy) * g.ow;
        Pick p{CUDART_INF_F, lane};
        for (int64_t oc = lane; oc < g.co; oc += 32) {
            const float v = __fadd_rn(conv_one(x, w, g, n, oy, ox, int(oc)), bias[oc]);
            p = update_pick(p, v, int(oc));
        }
        p = warp_min<32>(p);
        if (lane == 0) store_result<Save>(p, i, out, first, winners);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ unsigned residual(float x, unsigned hi) {
    return to_tf32(__fsub_rn(x, __uint_as_float(hi)));
}

// A column of Gg, with G = [1,0,0; 1/2,1/2,1/2; 1/2,-1/2,1/2; 0,0,1].
__device__ __forceinline__ float filter_vertical(const float* column, int r) {
    if (r == 0) return column[0];
    if (r == 3) return column[6];
    const float ends = column[0] + column[6];
    return 0.5f * (r == 1 ? ends + column[3] : ends - column[3]);
}

template <int Col>
__device__ __forceinline__ float filter_coord(const float* filter, int r) {
    if constexpr (Col == 0) {
        return filter_vertical(filter, r);
    } else if constexpr (Col == 3) {
        return filter_vertical(filter + 2, r);
    } else {
        const float ends = filter_vertical(filter, r) + filter_vertical(filter + 2, r);
        const float mid = filter_vertical(filter + 1, r);
        return 0.5f * (Col == 1 ? ends + mid : ends - mid);
    }
}

template <int Col>
__device__ __forceinline__ void pack_coord(
    const float* w, uint4* packed, int r, int kb, int nb, int lane) {
    const int oc = nb * 8 + (lane >> 2);
    const int ic = kb * 8 + (lane & 3);
    const float* f = w + (oc * kCin + ic) * 9;
    const float v0 = filter_coord<Col>(f, r);
    const float v1 = filter_coord<Col>(f + 4 * 9, r);
    const unsigned h0 = to_tf32(v0);
    const unsigned h1 = to_tf32(v1);
    const int i =
        (((r * 4 + Col) * kInputBlocks + kb) * kOutputBlocks + nb) * 32 + lane;
    packed[i] = make_uint4(h0, h1, residual(v0, h0), residual(v1, h1));
}

#endif

// One block per transform row and (input block, output block) pair.
__global__ void pack_winograd_filters(
    const float* __restrict__ w, uint4* __restrict__ packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int r = blockIdx.y;
    const int kb = blockIdx.x / kOutputBlocks;
    const int nb = blockIdx.x % kOutputBlocks;
    const int lane = threadIdx.x & 31;
    switch (threadIdx.x >> 5) {
        case 0: pack_coord<0>(w, packed, r, kb, nb, lane); break;
        case 1: pack_coord<1>(w, packed, r, kb, nb, lane); break;
        case 2: pack_coord<2>(w, packed, r, kb, nb, lane); break;
        case 3: pack_coord<3>(w, packed, r, kb, nb, lane); break;
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct Frag {
    float a, b, c, d;
};

__device__ __forceinline__ Frag add(Frag a, Frag b) {
    return {a.a + b.a, a.b + b.b, a.c + b.c, a.d + b.d};
}

__device__ __forceinline__ Frag sub(Frag a, Frag b) {
    return {a.a - b.a, a.b - b.b, a.c - b.c, a.d - b.d};
}

__device__ __forceinline__ void mma(
    Frag& d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d.a), "+f"(d.b), "+f"(d.c), "+f"(d.d)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool Interior>
__device__ __forceinline__ void stage_patch(
    const float* x, float* raw, int ih, int iw, int by, int bx) {
    // Each half-warp loads two rows of one channel, eight columns at a time
    // plus the two right halo columns.
    const int t = threadIdx.x;
    const int ic = t >> 4;
    const int col = t & 7;
    const int parity = (t >> 3) & 1;
    const float* image = x + int64_t(ic) * ih * iw;
    #pragma unroll
    for (int j = 0; j < kPatch / 2; ++j) {
        const int row = 2 * j + parity;
        const int iy = by + row;
        const int ix = bx + col;
        const int dst = ic * kRawChannelStride + row * kRawPitch + col;
        float v = 0.0f;
        if (Interior || (iy < ih && ix < iw)) {
            v = image[int64_t(iy) * iw + ix];
        }
        raw[dst] = v;
        if (col < 2) {
            float halo = 0.0f;
            if (Interior || (iy < ih && ix + 8 < iw)) {
                halo = image[int64_t(iy) * iw + ix + 8];
            }
            raw[dst + 8] = halo;
        }
    }
}

// Apply B^T to a vector. Applying it to rows and then columns gives B^T d B.
__device__ __forceinline__ Frag input_row(const float* p) {
    const float d0 = p[0], d1 = p[1], d2 = p[2], d3 = p[3];
    return {d0 - d2, d1 + d2, d2 - d1, d1 - d3};
}

__device__ __forceinline__ void split_store(
    unsigned* hi, unsigned* lo, int i, float v) {
    const unsigned h = to_tf32(v);
    hi[i] = h;
    lo[i] = residual(v, h);
}

__device__ __forceinline__ void store_input_row(
    unsigned* hi, unsigned* lo, int i, Frag v) {
    split_store(hi, lo, i, v.a);
    split_store(hi, lo, i + kCoordStride, v.b);
    split_store(hi, lo, i + 2 * kCoordStride, v.c);
    split_store(hi, lo, i + 3 * kCoordStride, v.d);
}

__device__ __forceinline__ void transform_input(
    const float* raw, unsigned* hi, unsigned* lo) {
    const int t = threadIdx.x;
    const int tile_half = t >> 7;
    const int ic = (t >> 3) & 15;
    const int tile_in_half = t & 7;
    const int tile = tile_half * 8 + tile_in_half;
    const int y = 2 * (tile >> 2);
    const int x = 2 * (tile & 3);
    const float* patch = raw + ic * kRawChannelStride + y * kRawPitch + x;

    const Frag r0 = input_row(patch);
    const Frag r1 = input_row(patch + kRawPitch);
    const Frag r2 = input_row(patch + 2 * kRawPitch);
    const Frag r3 = input_row(patch + 3 * kRawPitch);
    // t is exactly [half][channel][tile-within-half].
    store_input_row(hi, lo, t, sub(r0, r2));
    store_input_row(hi, lo, t + 4 * kCoordStride, add(r1, r2));
    store_input_row(hi, lo, t + 8 * kCoordStride, sub(r2, r1));
    store_input_row(hi, lo, t + 12 * kCoordStride, sub(r1, r3));
}

__device__ __forceinline__ Frag winograd_dot(
    const unsigned* hi, const unsigned* lo, const uint4* packed,
    int coord, int a_lane, int b_lane) {
    Frag main{0.0f, 0.0f, 0.0f, 0.0f};
    Frag corr{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kb = 0; kb < kInputBlocks; ++kb) {
        const int a = coord * kCoordStride + kb * 64 + a_lane;
        const uint4 b = __ldg(
            packed + ((coord * kInputBlocks + kb) * kOutputBlocks) * 32 + b_lane);
        const unsigned h0 = hi[a];
        const unsigned h1 = hi[a + 128];
        const unsigned h2 = hi[a + 32];
        const unsigned h3 = hi[a + 160];
        mma(main, h0, h1, h2, h3, b.x, b.y);
        mma(corr, h0, h1, h2, h3, b.z, b.w);
        mma(corr, lo[a], lo[a + 128], lo[a + 32], lo[a + 160], b.x, b.y);
    }
    return add(main, corr);
}

// Rows of A^T are [1,1,1,0] and [0,1,-1,-1].
// Apply the horizontal inverse immediately; keep only two fragments per row.
__device__ __forceinline__ void inverse_row(
    const unsigned* hi, const unsigned* lo, const uint4* packed,
    int r, int a_lane, int b_lane, Frag& left, Frag& right) {
    const int base = r * 4;
    const Frag m0 = winograd_dot(hi, lo, packed, base, a_lane, b_lane);
    const Frag m1 = winograd_dot(hi, lo, packed, base + 1, a_lane, b_lane);
    left = add(m0, m1);

    const Frag m2 = winograd_dot(hi, lo, packed, base + 2, a_lane, b_lane);
    left = add(left, m2);
    right = sub(m1, m2);

    const Frag m3 = winograd_dot(hi, lo, packed, base + 3, a_lane, b_lane);
    right = sub(right, m3);
}

// Raw input storage is dead after the transform barrier. Reuse it for
// [within-2x2-output][warp-half][Winograd-tile][warp-within-half].
union PatchOrMin {
    float raw[kCin * kRawChannelStride];
    uint2 partial[4 * 2 * 16 * 4];
};

__device__ __forceinline__ int partial_offset(int e, int tile, int warp) {
    const int swizzled_warp = (warp & 3) ^ (tile >> 2);
    return ((e * 2 + (warp >> 2)) * 16 + tile) * 4 + swizzled_warp;
}

__device__ __forceinline__ void write_partial_min(
    uint2* partial, Frag y, float b0, float b1, int e, int warp, int quad, int sublane) {
    const int c = warp * 8 + sublane * 2;
    Pick p = merge_pick(Pick{y.a + b0, c}, Pick{y.b + b1, c + 1});
    Pick q = merge_pick(Pick{y.c + b0, c}, Pick{y.d + b1, c + 1});
    p = warp_min<4>(p);
    q = warp_min<4>(q);
    if (sublane == 0) {
        partial[partial_offset(e, quad, warp)] = make_uint2(__float_as_uint(p.value), p.channel);
        partial[partial_offset(e, quad + 8, warp)] = make_uint2(__float_as_uint(q.value), q.channel);
    }
}

__device__ __forceinline__ Pick read_partial_min(
    const uint2* partial, int e, int tile, int warp) {
    const uint2 v = partial[partial_offset(e, tile, warp)];
    return Pick{__uint_as_float(v.x), int(v.y)};
}

// Repair non-finite winners in the original direct FP32 order. In particular,
// Winograd can spread an Inf/NaN to a neighboring site that does not use it.
__device__ __noinline__ Pick recompute_site(
    const float* site, const float* w, const float* bias, int64_t plane, int iw) {
    Pick p{CUDART_INF_F, 0};
    for (int oc = 0; oc < kCout; ++oc) {
        const float* filter = w + oc * kCin * 9;
        float sum = 0.0f;
        #pragma unroll 1
        for (int ic = 0; ic < kCin; ++ic) {
            const float* image = site + ic * plane;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    sum = __fmaf_rn(image[int64_t(r) * iw + s],
                                    filter[ic * 9 + r * 3 + s], sum);
                }
            }
        }
        p = update_pick(p, __fadd_rn(sum, bias[oc]), oc);
    }
    return p;
}

#endif

template <bool Save>
__global__ __launch_bounds__(kThreads, 3) void winograd_conv(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const uint4* __restrict__ packed,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned hi[kCoords * kCoordStride];
    __shared__ unsigned lo[kCoords * kCoordStride];
    __shared__ PatchOrMin scratch;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane >> 2;
    const int sublane = lane & 3;
    const int n = blockIdx.z;
    const int by = kTile * blockIdx.y;
    const int bx = kTile * blockIdx.x;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const float* batch = x + (int64_t(n) * kCin) * plane;

    if (by <= g.ih - kPatch && bx <= g.iw - kPatch) {
        stage_patch<true>(batch, scratch.raw, g.ih, g.iw, by, bx);
    } else {
        stage_patch<false>(batch, scratch.raw, g.ih, g.iw, by, bx);
    }
    __syncthreads();

    transform_input(scratch.raw, hi, lo);
    __syncthreads();

    const int a_lane = sublane * 8 + quad;
    const int b_lane = warp * 32 + lane;

    Frag y00, y01, y10, y11;
    inverse_row(hi, lo, packed, 0, a_lane, b_lane, y00, y01);
    inverse_row(hi, lo, packed, 1, a_lane, b_lane, y10, y11);
    y00 = add(y00, y10);
    y01 = add(y01, y11);
    // Roll these two iterations to reuse the transform body. Row 2
    // contributes to both output rows; row 3 only to the bottom row.
    #pragma unroll 1
    for (int r = 2; r < 4; ++r) {
        Frag left, right;
        inverse_row(hi, lo, packed, r, a_lane, b_lane, left, right);
        if (r == 2) {
            y00 = add(y00, left);
            y01 = add(y01, right);
        }
        y10 = sub(y10, left);
        y11 = sub(y11, right);
    }

    const int c = warp * 8 + sublane * 2;
    const float b0 = bias[c], b1 = bias[c + 1];
    write_partial_min(scratch.partial, y00, b0, b1, 0, warp, quad, sublane);
    write_partial_min(scratch.partial, y01, b0, b1, 1, warp, quad, sublane);
    write_partial_min(scratch.partial, y10, b0, b1, 2, warp, quad, sublane);
    write_partial_min(scratch.partial, y11, b0, b1, 3, warp, quad, sublane);
    __syncthreads();

    // Four lanes per output site. Each lane merges two of the eight warps.
    const int e = t >> 6;
    const int tile = (t >> 2) & 15;
    Pick p = merge_pick(
        read_partial_min(scratch.partial, e, tile, sublane),
        read_partial_min(scratch.partial, e, tile, sublane + 4));
    p = warp_min<4>(p);

    if (sublane == 0) {
        const int oy = by + 2 * (tile >> 2) + (e >> 1);
        const int ox = bx + 2 * (tile & 3) + (e & 1);
        if (oy < g.oh && ox < g.ow) {
            if (!isfinite(p.value)) {
                const float* site = batch + int64_t(oy) * g.iw + ox;
                p = recompute_site(site, weight, bias, plane, g.iw);
            }
            const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
            store_result<Save>(p, i, out, first, winners);
        }
    }
#endif
}

template <bool Save>
void launch(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& out, at::Tensor& first, at::Tensor& winners, Geometry g,
    bool use_winograd, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    if (use_winograd) {
        auto storage = at::empty({kPacked, 4}, x.options().dtype(at::kInt));
        auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
        pack_winograd_filters<<<dim3(kInputBlocks * kOutputBlocks, 4), 128, 0, stream>>>(
            wp, packed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid((g.ow + kTile - 1) / kTile, (g.oh + kTile - 1) / kTile, g.n);
        winograd_conv<Save><<<grid, kThreads, 0, stream>>>(xp, wp, bp, packed, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>(
            std::min<int64_t>((out.numel() - 1) / kDirectWarps + 1, 65535));
        general_conv<Save><<<blocks, kDirectThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace

std::vector<at::Tensor> fused_conv_min_forward(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups,
    bool save) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && bias.device() == x.device(),
                "expected input, weight, and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 input, weight, and bias");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2 &&
                stride[0] > 0 && stride[1] > 0 && padding[0] >= 0 && padding[1] >= 0 &&
                dilation[0] > 0 && dilation[1] > 0, "invalid convolution geometry");

    const int imax = std::numeric_limits<int>::max();
    for (const auto d : x.sizes()) TORCH_CHECK(d <= imax, "input dimension too large");
    for (const auto d : weight.sizes()) TORCH_CHECK(d <= imax, "weight dimension too large");
    TORCH_CHECK(groups > 0 && groups <= imax && x.size(1) > 0 &&
                weight.size(0) > 0 && x.size(1) == weight.size(1) * groups &&
                weight.size(0) % groups == 0 && bias.size(0) == weight.size(0),
                "invalid convolution channels");
    TORCH_CHECK(x.size(2) > 0 && x.size(3) > 0 &&
                weight.size(2) > 0 && weight.size(3) > 0, "empty spatial dimension");
    for (int i = 0; i < 2; ++i) {
        TORCH_CHECK(stride[i] <= imax && padding[i] <= imax && dilation[i] <= imax,
                    "convolution parameter too large");
    }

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
        int(padding[0]), int(padding[1]), int(dilation[0]), int(dilation[1]), int(groups)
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
        const bool use_winograd =
            g.ci == kCin && g.co == kCout && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && g.oh <= 65535 && g.ow <= imax - 16 &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;
        const auto xc = x.contiguous();
        const auto wc = weight.contiguous();
        const auto bc = bias.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

        if (save) {
            launch<true>(xc, wc, bc, out, first, winners, g, use_winograd, stream);
        } else {
            launch<false>(xc, wc, bc, out, first, winners, g, use_winograd, stream);
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""


# Set WINOGRAD_PTXAS_VERBOSE=1 on a fresh build to inspect registers and spill
# loads/stores for both winograd_conv specializations in the ptxas output.
_ptxas_verbose = os.getenv("WINOGRAD_PTXAS_VERBOSE") == "1"
_ext = load_inline(
    name="fused_conv_min_winograd_f2_tf32x3",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_conv_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _ptxas_verbose else []),
    verbose=_ptxas_verbose,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winners = _ext.fused_conv_min_forward(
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
                grad_conv, x, weight, None, stride, padding, dilation,
                False, (0, 0), groups, (need_x, need_w, False),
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
        return _ext.fused_conv_min_forward(*args, False)[0]


if __name__ == "__main__":
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", metavar="PATH", help="Path to the original tiled model.")
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()

    def reference(module, x):
        return module.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()

    def check_forward_and_backward(module, x):
        params = (x, module.conv.weight, module.conv.bias)
        actual = module(x)
        expected = reference(module, x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        grad_out = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, params, grad_out)
        expected_grads = torch.autograd.grad(expected, params, grad_out)
        for got, want in zip(actual_grads, expected_grads):
            torch.testing.assert_close(got, want, rtol=2e-5, atol=5e-6)

    with torch.backends.cudnn.flags(allow_tf32=False):
        # Output shapes: full 8x8 tiles, partial tiles on both axes, and 1x1.
        for ih, iw in ((10, 34), (11, 23), (3, 3)):
            check_forward_and_backward(
                model, torch.rand(2, 16, ih, iw, device="cuda", requires_grad=True)
            )

        # Channels 5 and 6 tie within one warp; 14 and 40 tie across warps.
        tie_model = ModelNew(16, 64, 3).cuda().eval()
        with torch.no_grad():
            w = tie_model.conv.weight
            w.copy_(w[:1].clone().expand_as(w))
            tie_model.conv.bias.fill_(2.0)
            tie_model.conv.bias[[5, 6, 14, 40]] = -0.25

        tx = torch.rand(2, 16, 11, 23, device="cuda", requires_grad=True)
        check_forward_and_backward(tie_model, tx)
        (bias_grad,) = torch.autograd.grad(tie_model(tx).sum(), tie_model.conv.bias)
        torch.testing.assert_close(
            bias_grad.nonzero().flatten(), torch.tensor([5], device="cuda")
        )

    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("original_conv_min", args.baseline)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        baseline = original.ModelNew(16, 64, 3).cuda().eval()
        baseline.load_state_dict(model.state_dict())

    x = torch.rand(128, 16, 256, 256, device="cuda")

    def time_forward(module):
        for _ in range(8):
            module(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            module(x)
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / args.iterations

    with torch.inference_mode():
        with torch.backends.cudnn.flags(allow_tf32=False):
            expected = reference(model, x)
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected

        # Time the whole forward, including the filter transform and packing.
        new_ms = time_forward(model)
        print(f"Winograd 8x8: {new_ms:.3f} ms/forward")
        if baseline is not None:
            old_ms = time_forward(baseline)
            print(f"Original: {old_ms:.3f} ms/forward; speedup: {old_ms / new_ms:.2f}x")
