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

constexpr int kThreads = 128;
constexpr int kWarps = 4;
constexpr int kFootprint = 8;
constexpr int kPatch = 10;
constexpr int kSites = 64;
constexpr int kComponents = 16;
constexpr int kSlices = 2;
constexpr int kChannelTiles = 8;
constexpr int kBStride = kSlices * kChannelTiles * 32;
constexpr int kAVStride = 16 * 16;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct alignas(8) Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update_pick(Pick p, float value, int channel) {
    // Candidates are visited in increasing channel order within each lane.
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

// Preserve the existing FP32 implementation for nonspecialized geometries.
template <bool Save>
__global__ void general_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners, Geometry g) {
    const int lane = threadIdx.x & 31;
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t sites = int64_t(g.n) * plane;

    for (int64_t i = int64_t(blockIdx.x) * kWarps + (threadIdx.x >> 5);
         i < sites; i += int64_t(gridDim.x) * kWarps) {
        const int n = i / plane;
        const int64_t site = i - int64_t(n) * plane;
        const int oy = site / g.ow;
        const int ox = site - int64_t(oy) * g.ow;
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

struct Four {
    float v[4];
};

__device__ __forceinline__ Four transform_g(float a, float b, float c) {
    // G times a column of a 3x3 cross-correlation filter.
    const float ac = a + c;
    return {{a, 0.5f * (ac + b), 0.5f * (ac - b), c}};
}

__device__ __forceinline__ Four transform_bt(float a, float b, float c, float d) {
    // B^T times a column of a 4x4 input tile.
    return {{a - c, b + c, c - b, b - d}};
}

__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ unsigned residual(float x, unsigned hi) {
    return to_tf32(__fsub_rn(x, __uint_as_float(hi)));
}

#endif

__global__ void pack_winograd_filters(
    const float* __restrict__ w, uint4* __restrict__ packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // One thread owns one B lane for all components. Its two filters become
    // the K=sub and K=sub+4 entries of the corresponding MMA B fragment.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = i & 31;
    const int j = (i >> 5) & 7;
    const int ks = i >> 8;
    const int oc = j * 8 + (lane >> 2);
    const int ic = ks * 8 + (lane & 3);
    const float* g0 = w + (oc * 16 + ic) * 9;
    const float* g1 = g0 + 4 * 9;

    Four h0[3], h1[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        h0[r] = transform_g(g0[3*r], g0[3*r + 1], g0[3*r + 2]);
        h1[r] = transform_g(g1[3*r], g1[3*r + 1], g1[3*r + 2]);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const Four u0 = transform_g(h0[0].v[c], h0[1].v[c], h0[2].v[c]);
        const Four u1 = transform_g(h1[0].v[c], h1[1].v[c], h1[2].v[c]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float v0 = u0.v[r];
            const float v1 = u1.v[r];
            const unsigned hi0 = to_tf32(v0);
            const unsigned hi1 = to_tf32(v1);
            packed[(4*r + c) * kBStride + i] =
                make_uint4(hi0, hi1, residual(v0, hi0), residual(v1, hi1));
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct AFrag {
    unsigned v0, v1, v2, v3;
};

// Array order: [channel tile within this warp][MMA destination register].
struct Frag {
    float v[2][4];
};

__device__ __forceinline__ AFrag load_a(const unsigned* p) {
    return {p[0], p[32], p[64], p[96]};
}

__device__ __forceinline__ void mma(
    float (&d)[4], const AFrag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void add_frag(Frag& a, const Frag& b) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) a.v[j][i] += b.v[j][i];
    }
}

__device__ __forceinline__ void sub_frag(Frag& a, const Frag& b) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) a.v[j][i] -= b.v[j][i];
    }
}

__device__ __forceinline__ Frag component_product(
    const unsigned* sh_hi, const unsigned* sh_lo, const uint4* packed,
    int component, int warp, int lane) {
    Frag main{}, correction{};
    const int ai = component * kAVStride + lane;
    const int bi = component * kBStride + warp * 64 + lane;

    #pragma unroll
    for (int ks = 0; ks < kSlices; ++ks) {
        const AFrag hi = load_a(sh_hi + ai + ks * 128);
        const AFrag lo = load_a(sh_lo + ai + ks * 128);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 b = __ldg(packed + bi + ks * kChannelTiles * 32 + j * 32);
            mma(main.v[j], hi, b.x, b.y);
            mma(correction.v[j], hi, b.z, b.w);
            mma(correction.v[j], lo, b.x, b.y);
        }
    }
    add_frag(main, correction);
    return main;
}

union Scratch {
    float patch[4 * kPatch * kPatch * 4];
    Pick picks[kWarps * kSites];
};

__device__ __forceinline__ int patch_index(int ic, int y, int x) {
    // Place four channels side by side. The y-dependent XOR gives groups
    // reading the two tile rows opposite x parities in the shared banks.
    const int sx = x ^ ((y >> 1) & 1);
    return (((ic >> 2) * kPatch + y) * kPatch + sx) * 4 + (ic & 3);
}

template <bool Interior>
__device__ __forceinline__ void load_patch(
    const float* x, float* patch, const Geometry& g, int n, int by, int bx) {
    const int lx = threadIdx.x & 15;
    if (lx >= kPatch) return;

    const int lane_c = threadIdx.x >> 4;
    const int ix = bx + lx;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const int64_t base = (int64_t(n) * 16 + lane_c) * plane
                        + int64_t(by) * g.iw + ix;

    #pragma unroll 2
    for (int y = 0; y < kPatch; ++y) {
        const bool valid = Interior || (by + y < g.ih && ix < g.iw);
        float a = 0.0f, b = 0.0f;
        if (valid) {
            const int64_t i = base + int64_t(y) * g.iw;
            a = x[i];
            b = x[i + 8 * plane];
        }
        patch[patch_index(lane_c, y, lx)] = a;
        patch[patch_index(lane_c + 8, y, lx)] = b;
    }
}

__device__ __forceinline__ void stage_input(
    const float* patch, unsigned* sh_hi, unsigned* sh_lo,
    int warp, int lane) {
    const int quad = lane >> 2;
    const int ic = warp * 4 + (lane & 3);
    const int x0 = 2 * (quad & 3);

    // During staging a warp owns a group of four input channels. Later each
    // warp reads all 16 channels, one group of eight per MMA K step.
    #pragma unroll 1
    for (int m = 0; m < 2; ++m) {
        const int y0 = 2 * (quad >> 2) + 4 * m;
        Four h[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int y = y0 + r;
            h[r] = transform_bt(
                patch[patch_index(ic, y, x0)],
                patch[patch_index(ic, y, x0 + 1)],
                patch[patch_index(ic, y, x0 + 2)],
                patch[patch_index(ic, y, x0 + 3)]);
        }

        // Offsets 0, 32, 64, 96 within a slice correspond to:
        // (M=quad,K=sub), (M=quad+8,K=sub),
        // (M=quad,K=sub+4), (M=quad+8,K=sub+4).
        const int dst = warp * 64 + m * 32 + lane;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const Four v = transform_bt(h[0].v[c], h[1].v[c], h[2].v[c], h[3].v[c]);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = (4*r + c) * kAVStride + dst;
                const unsigned hi = to_tf32(v.v[r]);
                sh_hi[i] = hi;
                sh_lo[i] = residual(v.v[r], hi);
            }
        }
    }
}

__device__ __forceinline__ void publish_picks(
    const Frag& f, const float (&b)[2][2], Pick* picks,
    int warp, int lane, int pixel) {
    const int sub = lane & 3;
    const int c0 = warp * 16 + sub * 2;
    Pick p{CUDART_INF_F, c0}, q{CUDART_INF_F, c0};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = c0 + 8*j;
        p = update_pick(p, __fadd_rn(f.v[j][0], b[j][0]), c);
        p = update_pick(p, __fadd_rn(f.v[j][1], b[j][1]), c + 1);
        q = update_pick(q, __fadd_rn(f.v[j][2], b[j][0]), c);
        q = update_pick(q, __fadd_rn(f.v[j][3], b[j][1]), c + 1);
    }
    p = warp_min<4>(p);
    q = warp_min<4>(q);
    if (sub == 0) {
        const int tile = lane >> 2;
        const int site = (tile >> 2) * 16 + (tile & 3) * 2 + pixel;
        picks[warp * kSites + site] = p;
        picks[warp * kSites + site + 32] = q;
    }
}

__device__ __noinline__ Pick recompute_site(
    const float* x, const float* w, const float* bias, const Geometry& g,
    int n, int oy, int ox) {
    Pick p{CUDART_INF_F, 0};
    for (int oc = 0; oc < 64; ++oc) {
        const float v = __fadd_rn(conv_one(x, w, g, n, oy, ox, oc), bias[oc]);
        p = update_pick(p, v, oc);
    }
    return p;
}

#endif

template <bool Save>
__global__ __launch_bounds__(kThreads, 4) void winograd_conv(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const uint4* __restrict__ packed,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 32 KiB for transformed input plus 6.25 KiB for the patch. Reuse
    // the patch allocation for the epilogue after the staging barrier.
    __shared__ unsigned sh_hi[kComponents * kAVStride];
    __shared__ unsigned sh_lo[kComponents * kAVStride];
    __shared__ Scratch scratch;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.z;
    const int by = blockIdx.y * kFootprint;
    const int bx = blockIdx.x * kFootprint;

    if (by <= g.ih - kPatch && bx <= g.iw - kPatch) {
        load_patch<true>(x, scratch.patch, g, n, by, bx);
    } else {
        load_patch<false>(x, scratch.patch, g, n, by, bx);
    }
    __syncthreads();
    stage_input(scratch.patch, sh_hi, sh_lo, warp, lane);
    __syncthreads();

    Frag y00{}, y01{}, y10{}, y11{};
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        // First apply the inverse transform across the four columns.
        // The second output does not use column zero, and the first
        // does not use column three.
        const int t = r * 4;
        Frag left = component_product(sh_hi, sh_lo, packed, t, warp, lane);
        Frag right = component_product(sh_hi, sh_lo, packed, t + 1, warp, lane);
        add_frag(left, right);
        {
            const Frag m2 = component_product(sh_hi, sh_lo, packed, t + 2, warp, lane);
            add_frag(left, m2);
            sub_frag(right, m2);
        }
        {
            const Frag m3 = component_product(sh_hi, sh_lo, packed, t + 3, warp, lane);
            sub_frag(right, m3);
        }

        // Fold this row into the two vertical outputs before computing
        // the next row. No array of 16 MMA results is materialized.
        if (r == 0) {
            y00 = left;
            y01 = right;
        } else if (r == 1) {
            add_frag(y00, left);
            add_frag(y01, right);
            y10 = left;
            y11 = right;
        } else if (r == 2) {
            add_frag(y00, left);
            add_frag(y01, right);
            sub_frag(y10, left);
            sub_frag(y11, right);
        } else {
            sub_frag(y10, left);
            sub_frag(y11, right);
        }
    }

    const int c0 = warp * 16 + (lane & 3) * 2;
    const float b[2][2]{
        {bias[c0], bias[c0 + 1]},
        {bias[c0 + 8], bias[c0 + 9]}
    };

    publish_picks(y00, b, scratch.picks, warp, lane, 0);
    publish_picks(y01, b, scratch.picks, warp, lane, 1);
    publish_picks(y10, b, scratch.picks, warp, lane, 8);
    publish_picks(y11, b, scratch.picks, warp, lane, 9);
    __syncthreads();

    if (tid < kSites) {
        const int oy = by + (tid >> 3);
        const int ox = bx + (tid & 7);
        if (oy < g.oh && ox < g.ow) {
            Pick p = scratch.picks[tid];
            #pragma unroll
            for (int j = 1; j < kWarps; ++j) {
                p = merge_pick(p, scratch.picks[j * kSites + tid]);
            }
            // In particular, TF32 splitting Inf introduces a NaN in the
            // residual. Repair only suspect spatial sites with direct FP32.
            if (!isfinite(p.value)) {
                p = recompute_site(x, weight, bias, g, n, oy, ox);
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
    bool specialized, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    if (specialized) {
        auto storage = at::empty(
            {kComponents, kSlices, kChannelTiles, 32, 4},
            x.options().dtype(at::kInt));
        auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
        static_assert(kBStride % kThreads == 0, "pack launches exactly kBStride threads");
        pack_winograd_filters<<<kBStride / kThreads, kThreads, 0, stream>>>(wp, packed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid(
            (g.ow - 1) / kFootprint + 1,
            (g.oh - 1) / kFootprint + 1,
            g.n);
        winograd_conv<Save><<<grid, kThreads, 0, stream>>>(
            xp, wp, bp, packed, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>(
            std::min<int64_t>((out.numel() - 1) / kWarps + 1, 65535));
        general_conv<Save><<<blocks, kThreads, 0, stream>>>(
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

    const auto imax = std::numeric_limits<int>::max();
    for (auto d : x.sizes()) TORCH_CHECK(d <= imax, "input dimension too large");
    for (auto d : weight.sizes()) TORCH_CHECK(d <= imax, "weight dimension too large");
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
        const bool specialized =
            g.ci == 16 && g.co == 64 && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && g.oh <= 65535 && g.ow <= imax - kFootprint &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;
        const auto xc = x.contiguous();
        const auto wc = weight.contiguous();
        const auto bc = bias.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

        if (save) {
            launch<true>(xc, wc, bc, out, first, winners, g, specialized, stream);
        } else {
            launch<false>(xc, wc, bc, out, first, winners, g, specialized, stream);
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""


# Set CONV_MIN_PTXAS_REPORT=1 before a fresh build to see the register
# allocation, stack-frame size, and spill counts for both Save variants.
_report_ptxas = os.environ.get("CONV_MIN_PTXAS_REPORT") == "1"
_ext = load_inline(
    name="fused_a100_conv_min_tanh_winograd_f2_tf32x3",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_conv_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _report_ptxas else []),
    verbose=_report_ptxas,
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
    # Run this file on the target GPU to obtain correctness and timing results.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-kernel", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()

    def saved_forward(module, x):
        c = module.conv
        return _ext.fused_conv_min_forward(
            x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups, True
        )

    def check_forward_backward(module, x):
        c = module.conv
        values, indices = c(x).min(dim=1, keepdim=True)
        first = values.tanh()
        expected = first.tanh()
        actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        with torch.no_grad():
            _, saved_first, winners = saved_forward(module, x)
            torch.testing.assert_close(saved_first, first, rtol=1e-5, atol=2e-6)
            # Check routing explicitly: a near-tie can pass the value
            # tolerance while changing the channel that receives the gradient.
            torch.testing.assert_close(winners, indices.to(winners.dtype), rtol=0, atol=0)

        grad_out = torch.randn_like(actual)
        inputs = (x, c.weight, c.bias)
        grads = torch.autograd.grad(actual, inputs, grad_out)
        refs = torch.autograd.grad(expected, inputs, grad_out)
        for a, b in zip(grads, refs):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-6)

    with torch.backends.cudnn.flags(allow_tf32=False):
        for ih, iw in ((6, 34), (7, 23), (10, 34), (11, 23), (3, 3), (19, 20)):
            check_forward_backward(
                model, torch.rand(2, 16, ih, iw, device="cuda", requires_grad=True)
            )

        # Force a minimum shared by channels in different warps.
        tied = ModelNew(16, 64, 3).cuda().eval()
        with torch.no_grad():
            tied.conv.weight.zero_()
            tied.conv.bias.fill_(1.0)
            tied.conv.bias[7] = -0.125
            tied.conv.bias[23] = -0.125
            tied.conv.bias[63] = -0.125
        check_forward_backward(
            tied, torch.rand(2, 16, 11, 15, device="cuda", requires_grad=True)
        )

        # Check the exceptional-value repair at a bottom/right tail. An
        # exception can influence a Winograd tile but must not leak outside
        # its actual 3x3 receptive field.
        with torch.no_grad():
            tied.conv.weight.fill_(1.0)
            tied.conv.bias.zero_()
            edge = torch.zeros(3, 16, 11, 13, device="cuda")
            exc = edge.new_tensor([float("nan"), float("inf"), -float("inf")])
            edge[:, 0, 9, 10] = exc
            bad_out, bad_first, bad_winners = saved_forward(tied, edge)
            raw = torch.zeros_like(bad_out)
            raw[:, :, 7:9, 8:11] = exc.view(3, 1, 1, 1)
            torch.testing.assert_close(bad_first, raw.tanh(), equal_nan=True)
            torch.testing.assert_close(bad_out, raw.tanh().tanh(), equal_nan=True)
            torch.testing.assert_close(
                bad_winners, torch.zeros_like(bad_winners), atol=0, rtol=0
            )

    x = torch.rand(128, 16, 256, 256, device="cuda")
    with torch.inference_mode():
        with torch.backends.cudnn.flags(allow_tf32=False):
            expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected
        print("Forward, saved-winner, gradient, tail, tie, and non-finite checks passed.")

        for _ in range(8):
            model(x)
        torch.cuda.synchronize()

        iterations = 30
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            model(x)
        stop.record()
        stop.synchronize()
        forward_ms = start.elapsed_time(stop) / iterations
        print(f"Forward: {forward_ms:.3f} ms (5.30 ms baseline, {5.30 / forward_ms:.2f}x)")

        if args.profile_kernel:
            from torch.profiler import ProfilerActivity, profile

            iterations = 10
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(iterations):
                    model(x)
                torch.cuda.synchronize()
            events = [
                e for e in prof.events()
                if e.device_type.name == "CUDA" and "winograd_conv" in e.name
            ]
            if len(events) != iterations:
                raise RuntimeError(f"Expected {iterations} Winograd launches, found {len(events)}")
            kernel_ms = sum(e.time_range.elapsed_us() for e in events) / (1000 * iterations)
            print(
                f"Winograd kernel: {kernel_ms:.3f} ms "
                f"(5.06 ms baseline, {5.06 / kernel_ms:.2f}x)"
            )
