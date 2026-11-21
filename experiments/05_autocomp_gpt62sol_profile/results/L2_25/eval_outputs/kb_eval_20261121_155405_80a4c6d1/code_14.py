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
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kIn = 16;
constexpr int kOut = 64;
constexpr int kWinThreads = 128;
constexpr int kPairs = 16;
constexpr int kTileWidth = 2 * kPairs;
constexpr int kTransforms = 16;
constexpr int kKGroups = kIn / 8;
constexpr int kOutWarps = kOut / 16;

constexpr int kWeightWarpPitch = 2 * 32;
constexpr int kWeightKPitch = kOutWarps * kWeightWarpPitch;
constexpr int kWeightTPitch = kKGroups * kWeightKPitch;
constexpr int kPackedVectors = kTransforms * kWeightTPitch;

constexpr int kInputTPitch = kKGroups * 4 * kPairs;
constexpr int kInputVectors = kTransforms * kInputTPitch;

constexpr int kRawRow = kTileWidth + 2;
constexpr int kRawChannel = 4 * kRawRow + 1;
constexpr int kSpatialPitch = 36;  // float2 units per output channel

static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16);
static_assert(kPackedVectors * sizeof(uint4) ==
              kTransforms * kIn * kOut * sizeof(uint2));
static_assert(kInputVectors * sizeof(uint4) == 32 * 1024);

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
    // Channel order preserves the first tie and the first NaN.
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

// General FP32 path, also used to repair nonfinite Winograd positions.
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

__device__ __forceinline__ uint4 pack_pair(uint2 a, uint2 b) {
    return make_uint4(a.x, a.y, b.x, b.y);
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

// One row of G for F(2,3). Applying it twice gives GgG^T.
__device__ __forceinline__ float filter_transform(
    float a, float b, float c, int t) {
    if (t == 0) return a;
    if (t == 3) return c;
    return 0.5f * ((a + c) + (t == 1 ? b : -b));
}

__device__ __forceinline__ uint2 transformed_weight(
    const float* w, int u, int v) {
    const float a = filter_transform(w[0], w[3], w[6], u);
    const float b = filter_transform(w[1], w[4], w[7], u);
    const float c = filter_transform(w[2], w[5], w[8], u);
    return split(filter_transform(a, b, c, v));
}

__global__ void pack_winograd_weights(
    const float* __restrict__ weight, uint4* __restrict__ packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kPackedVectors) return;

    // [transform][K group][output warp][register pair][lane].
    // Registers (0,1) and (2,3) each share an input channel and differ
    // by eight in the output channel.
    const int lane = i & 31;
    const int reg_pair = (i / 32) & 1;
    const int out_warp = (i / kWeightWarpPitch) % kOutWarps;
    const int k_group = (i / kWeightKPitch) % kKGroups;
    const int t = i / kWeightTPitch;
    const int u = t >> 2;
    const int v = t & 3;
    const int oc0 = 16 * out_warp + (lane >> 2);
    const int ic = 8 * k_group + (lane & 3) + 4 * reg_pair;
    const float* w0 = weight + (oc0 * kIn + ic) * 9;
    const float* w1 = w0 + 8 * kIn * 9;

    packed[i] = pack_pair(
        transformed_weight(w0, u, v), transformed_weight(w1, u, v));
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ __forceinline__ float4 input_transform(
    float a, float b, float c, float d) {
    return make_float4(a - c, b + c, c - b, b - d);
}

__device__ __forceinline__ float4 horizontal(const float* row) {
    return input_transform(row[0], row[1], row[2], row[3]);
}

__device__ __forceinline__ void store_input_transform(
    uint4* dst, int u, float4 a, float4 b) {
    dst += 4 * u * kInputTPitch;
    dst[0 * kInputTPitch] = pack_pair(split(a.x), split(b.x));
    dst[1 * kInputTPitch] = pack_pair(split(a.y), split(b.y));
    dst[2 * kInputTPitch] = pack_pair(split(a.z), split(b.z));
    dst[3 * kInputTPitch] = pack_pair(split(a.w), split(b.w));
}

__device__ __forceinline__ uint4 load_shared_uint4(const uint4* p) {
    // Request one aligned vector load instead of letting four scalar
    // consumers drive scalarization of the shared-memory read.
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    uint4 v;
    asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "r"(addr)
        : "memory");
    return v;
}

struct Fragments {
    float4 f[2];
};

__device__ __forceinline__ Fragments add_frag(Fragments a, Fragments b) {
    return Fragments{{add4(a.f[0], b.f[0]), add4(a.f[1], b.f[1])}};
}

__device__ __forceinline__ Fragments sub_frag(Fragments a, Fragments b) {
    return Fragments{{sub4(a.f[0], b.f[0]), sub4(a.f[1], b.f[1])}};
}

__device__ __forceinline__ Fragments winograd_product(
    const uint4* packed, const uint4* in, int t, int warp, int lane) {
    const int lk = lane & 3;
    const int lg = lane >> 2;
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    Fragments hi{{zero, zero}};
    Fragments correction{{zero, zero}};

    const uint4* a_base = packed + t * kWeightTPitch +
                          warp * kWeightWarpPitch + lane;
    const uint4* b_base = in + (t * kKGroups * 4 + lk) * kPairs;
    const int tile0 = lg ^ (lk << 1);

    #pragma unroll
    for (int k = 0; k < kKGroups; ++k) {
        const uint4* a = a_base + k * kWeightKPitch;
        // Each load covers a contiguous 32 * 16 bytes across the warp.
        const uint4 a01 = __ldg(a);
        const uint4 a23 = __ldg(a + 32);
        const uint4* b = b_base + k * 4 * kPairs;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            // The XOR only changes bits 1 and 2, so tile0 + 8*j is
            // equivalent to (8*j + lg) ^ (lk << 1).
            const uint4 bj = load_shared_uint4(b + tile0 + 8 * j);
            mma(hi.f[j], a01.x, a01.z, a23.x, a23.z, bj.x, bj.z);
            mma(correction.f[j], a01.y, a01.w, a23.y, a23.w, bj.x, bj.z);
            mma(correction.f[j], a01.x, a01.z, a23.x, a23.z, bj.y, bj.w);
        }
    }
    return add_frag(hi, correction);
}

struct WinogradInput {
    float raw[kIn * kRawChannel];
    alignas(16) uint4 transformed[kInputVectors];
};

static_assert(offsetof(WinogradInput, transformed) % alignof(uint4) == 0);

union WinogradShared {
    WinogradInput input;
    float2 spatial[kOut * kSpatialPitch];
};

__device__ __forceinline__ void store_spatial_row(
    float2* spatial, Fragments left, Fragments right,
    int oc, int lane_k, int row) {
    // Even columns occupy the first eight float2s; odd columns the next eight.
    // Each float2 holds results from two adjacent Winograd tiles.
    const int base = oc * kSpatialPitch + row * 16 + lane_k;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 l = left.f[j];
        const float4 r = right.f[j];
        const int p = base + 4 * j;
        spatial[p] = make_float2(l.x, l.y);
        spatial[p + 8] = make_float2(r.x, r.y);
        spatial[p + 8 * kSpatialPitch] = make_float2(l.z, l.w);
        spatial[p + 8 * kSpatialPitch + 8] = make_float2(r.z, r.w);
    }
}

template <bool Save>
__global__ __launch_bounds__(kWinThreads) void winograd_forward(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const uint4* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    __shared__ WinogradShared shared;
    __shared__ float shared_bias[kOut];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.z;
    const int64_t r0 = int64_t(blockIdx.y) * 2;
    const int64_t s0 = int64_t(blockIdx.x) * kTileWidth;
    const int64_t plane = g.h * g.w;

    if (tid < kOut) shared_bias[tid] = bias[tid];

    // Each warp stages one of the four input rows, including its halo.
    float* raw = shared.input.raw;
    const bool valid = r0 + warp < g.h && s0 + lane < g.w;
    #pragma unroll 4
    for (int ic = 0; ic < kIn; ++ic) {
        float value = 0.f;
        if (valid) {
            value = x[(int64_t(n) * kIn + ic) * plane +
                      (r0 + warp) * g.w + s0 + lane];
        }
        raw[ic * kRawChannel + warp * kRawRow + lane] = value;
    }

    const int halo_ic = lane >> 1;
    const int halo_col = kTileWidth + (lane & 1);
    float halo = 0.f;
    if (r0 + warp < g.h && s0 + halo_col < g.w) {
        halo = x[(int64_t(n) * kIn + halo_ic) * plane +
                 (r0 + warp) * g.w + s0 + halo_col];
    }
    raw[halo_ic * kRawChannel + warp * kRawRow + halo_col] = halo;
    __syncthreads();

    // [transform][K group][K lane][tile ^ (K lane << 1)].
    // One producer owns both B registers for a tile and K lane.
    const int p = tid & (kPairs - 1);
    const int group_lane = tid / kPairs;
    const int k_group = group_lane >> 2;
    const int k_lane = group_lane & 3;
    const int ic0 = 8 * k_group + k_lane;
    const float* src0 = raw + ic0 * kRawChannel + 2 * p;
    const float* src1 = src0 + 4 * kRawChannel;
    uint4* dst = shared.input.transformed + group_lane * kPairs +
                 (p ^ (k_lane << 1));

    // Keep the middle rows for reuse. Load each outer row only where
    // needed, rather than keeping both channels' full transforms live.
    const float4 a1 = horizontal(src0 + kRawRow);
    const float4 b1 = horizontal(src1 + kRawRow);
    const float4 a2 = horizontal(src0 + 2 * kRawRow);
    const float4 b2 = horizontal(src1 + 2 * kRawRow);

    store_input_transform(
        dst, 0, sub4(horizontal(src0), a2), sub4(horizontal(src1), b2));
    store_input_transform(dst, 1, add4(a1, a2), add4(b1, b2));
    store_input_transform(dst, 2, sub4(a2, a1), sub4(b2, b1));
    store_input_transform(
        dst, 3, sub4(a1, horizontal(src0 + 3 * kRawRow)),
                sub4(b1, horizontal(src1 + 3 * kRawRow)));
    __syncthreads();

    // A^T M A: invert one transform row at a time to limit live registers.
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    Fragments top_l{{zero, zero}}, top_r{{zero, zero}};
    Fragments bot_l{{zero, zero}}, bot_r{{zero, zero}};
    #pragma unroll 1
    for (int u = 0; u < 4; ++u) {
        const uint4* in = shared.input.transformed;
        const int t = 4 * u;
        const auto m0 = winograd_product(packed, in, t,     warp, lane);
        const auto m1 = winograd_product(packed, in, t + 1, warp, lane);
        const auto m2 = winograd_product(packed, in, t + 2, warp, lane);
        const auto l = add_frag(add_frag(m0, m1), m2);
        const auto m3 = winograd_product(packed, in, t + 3, warp, lane);
        const auto r = sub_frag(sub_frag(m1, m2), m3);

        if (u == 0) {
            top_l = l;
            top_r = r;
        } else if (u == 1) {
            top_l = add_frag(top_l, l);
            top_r = add_frag(top_r, r);
            bot_l = l;
            bot_r = r;
        } else if (u == 2) {
            top_l = add_frag(top_l, l);
            top_r = add_frag(top_r, r);
            bot_l = sub_frag(bot_l, l);
            bot_r = sub_frag(bot_r, r);
        } else {
            bot_l = sub_frag(bot_l, l);
            bot_r = sub_frag(bot_r, r);
        }
    }

    // Reuse the input buffer for the spatial values consumed by the minimum.
    __syncthreads();
    const int oc = 16 * warp + (lane >> 2);
    store_spatial_row(shared.spatial, top_l, top_r, oc, lane & 3, 0);
    store_spatial_row(shared.spatial, bot_l, bot_r, oc, lane & 3, 1);
    __syncthreads();

    if (tid < 2 * kTileWidth) {
        const int local_row = tid / kTileWidth;
        const int local_col = tid % kTileWidth;
        const int64_t r = r0 + local_row;
        const int64_t s = s0 + local_col;
        if (r < g.oh && s < g.ow) {
            const int pair = local_col >> 1;
            const int q = 16 * local_row + 8 * (local_col & 1) + (pair >> 1);
            MinResult lo{CUDART_INF_F, 0};
            MinResult high{CUDART_INF_F, 32};
            unsigned nonfinite = 0;

            #pragma unroll 4
            for (int c = 0; c < 32; ++c) {
                const float2 a = shared.spatial[c * kSpatialPitch + q];
                const float2 b = shared.spatial[(c + 32) * kSpatialPitch + q];
                const float av = (pair & 1) ? a.y : a.x;
                const float bv = (pair & 1) ? b.y : b.x;
                nonfinite |= unsigned(!isfinite(av)) | unsigned(!isfinite(bv));
                update<Save>(lo, __fadd_rn(av, shared_bias[c]), c);
                update<Save>(high, __fadd_rn(bv, shared_bias[c + 32]), c + 32);
            }

            update<Save>(lo, high.value, high.channel);
            if (nonfinite) {
                lo = direct_position<Save>(x, weight, bias, g, n, r, s);
            }
            const int64_t dst = (int64_t(n) * g.oh + r) * g.ow + s;
            finish<Save>(lo, dst, out, first, winners);
        }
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

    // Two old uint2 records occupy one uint4; allocation size is unchanged.
    // Repack on the current stream so in-place weight edits remain visible.
    auto storage = at::empty({4 * kPackedVectors}, weight.options().dtype(at::kInt));
    auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
    pack_winograd_weights<<<
        (kPackedVectors + kThreads - 1) / kThreads, kThreads, 0, stream
    >>>(wp, packed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid(
        static_cast<unsigned>((g.ow + kTileWidth - 1) / kTileWidth),
        static_cast<unsigned>((g.oh + 1) / 2),
        static_cast<unsigned>(g.n));
    winograd_forward<Save><<<grid, kWinThreads, 0, stream>>>(
        xp, wp, packed, bp, op, fp, ip, g);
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


_report_ptxas = os.environ.get("WINOGRAD_PTXAS_VERBOSE") == "1"
_ext = load_inline(
    name="a100_fused_conv_min_double_tanh_winograd_vec128",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_forward", "make_conv_grad"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (
        ["-lineinfo", "-Xptxas=-v"] if _report_ptxas else []
    ),
    verbose=_report_ptxas,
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
    # Optional bitwise comparison:
    # WINOGRAD_BASELINE_FILE=/path/to/original.py python optimized.py
    #
    # For codegen, build with WINOGRAD_PTXAS_VERBOSE=1 and run
    # cuobjdump --dump-sass on the extension .so printed below. Check
    # winograd_forward<false> for LDG.E.128 / LDS.128 and inspect the
    # ptxas register and spill reports. Use Nsight Compute on the full-size
    # <false> launch to compare kernel time against 5.47 ms and inspect
    # operand-load instruction counts and shared-memory bank conflicts.
    baseline_file = os.environ.get("WINOGRAD_BASELINE_FILE")
    baseline_ext = None
    if baseline_file:
        import runpy

        baseline_ext = runpy.run_path(baseline_file)["_ext"]

    if _report_ptxas:
        print(f"Extension binary: {_ext.__file__}")

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    conv = model.conv
    args = (conv.stride, conv.padding, conv.dilation, conv.groups)

    def reference(inp):
        return conv(inp).min(dim=1, keepdim=True).values.tanh().tanh()

    def check_forward(inp):
        new_out = model(inp)
        torch.testing.assert_close(new_out, reference(inp), rtol=1e-5, atol=2e-6)
        if baseline_ext is not None:
            ext_args = (inp, conv.weight, conv.bias, *args)
            old_out = baseline_ext.fused_forward(*ext_args, False)[0]
            assert torch.equal(new_out.view(torch.int32), old_out.view(torch.int32))
            new_saved = _ext.fused_forward(*ext_args, True)
            old_saved = baseline_ext.fused_forward(*ext_args, True)
            for a, b in zip(new_saved, old_saved):
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))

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

    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        check_forward(torch.rand(2, 16, 15, 37, device="cuda", dtype=torch.float32))
        x = torch.rand(128, 16, 256, 256, device="cuda", dtype=torch.float32)
        check_forward(x)
        if baseline_ext is not None:
            print("Bitwise outputs, saved activations, and winners matched on both shapes.")
        ms = time_cuda(lambda: model(x))
        print(f"Vectorized forward, including packing: {ms:.3f} ms")
        print(f"Speedup vs. supplied 6.22 ms forward baseline: {6.22 / ms:.2f}x")
        if baseline_ext is not None:
            old_ms = time_cuda(
                lambda: baseline_ext.fused_forward(
                    x, conv.weight, conv.bias, *args, False
                )[0]
            )
            print(f"Original forward extension: {old_ms:.3f} ms")
        del x

    with torch.backends.cudnn.flags(allow_tf32=False):
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[0, 0, 1, 1] = 0.5
            conv.weight[1, 0, 1, 1] = -0.5
            conv.bias.fill_(1.0)
            conv.bias[0] = 0.03125
            conv.bias[1] = -0.03125
            x_grad = torch.rand(2, 16, 15, 37, device="cuda", dtype=torch.float32)
            x_grad[:, 0].copy_(
                torch.randint(0, 2, (2, 15, 37), device="cuda").float() - 0.5
            )
            _, first, winner = _ext.fused_forward(
                x_grad, conv.weight, conv.bias, *args, True
            )
            ref_min = conv(x_grad).min(dim=1, keepdim=True)
            torch.testing.assert_close(winner.long(), ref_min.indices)
            torch.testing.assert_close(
                first, ref_min.values.tanh(), rtol=1e-5, atol=2e-6
            )

        x_grad.requires_grad_()
        dy = torch.randn(2, 1, 35, 13, device="cuda").transpose(-1, -2)
        inputs = (x_grad, conv.weight, conv.bias)
        grads = torch.autograd.grad(model(x_grad), inputs, dy)
        grads_ref = torch.autograd.grad(reference(x_grad), inputs, dy)
        for actual, expected in zip(grads, grads_ref):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        print("Odd-size output, saved winners, and first-order gradients passed.")
