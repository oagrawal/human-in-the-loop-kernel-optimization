import os

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> conv_min_screen(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    bool save);

at::Tensor conv_min_seed_grad(
    const at::Tensor& grad_out,
    const at::Tensor& out,
    const at::Tensor& first,
    const at::Tensor& winners);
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
#include <vector>

namespace {

constexpr int TX = 16;
constexpr int TY = 8;
constexpr int IR = TY + 2;
constexpr int CI = 16;
constexpr int CO = 64;
constexpr int TAPS = 9;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;
constexpr int NT = CO / 8;
constexpr int PANEL = 4;

constexpr int HP = 24;
constexpr int HR = (CI / 2) * HP;

// The extra four words skew the channel planes for the staging stores.
// Rows four apart are 16 banks apart for the refinement loads.
constexpr int XP = 20;
constexpr int XC = IR * XP + 4;

struct Geometry {
    int ih, iw, oh, ow;
};

struct Packed {
    uint2 half_w[TAPS * NT * 32];
    // Each vector contains four successive taps in scalar-FMA order.
    // Keep the ninth tap separate so refinement needs no padded load.
    float4 exact0[CI * CO];
    float4 exact1[CI * CO];
    float exact8[CI * CO];
    float max_wq_l1;
    float max_w_error_l1;
    float max_bias;
    int bad;
};

__device__ __forceinline__ unsigned abs_bits(float v) {
    return __float_as_uint(v) & 0x7fffffffu;
}

__device__ __forceinline__ unsigned warp_max(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, x);
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const unsigned v = __shfl_xor_sync(0xffffffffu, x, d);
        x = x > v ? x : v;
    }
    return x;
#endif
}

__device__ __forceinline__ unsigned half_bits(__half2 h) {
    const __half2_raw raw = h;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ unsigned weight_pair(
    float a, float b, float& qnorm, float& enorm) {
    const float sa = a * 0x1p8f;
    const float sb = b * 0x1p8f;
    const __half2 h = __floats2half2_rn(sa, sb);
    const float2 q = __half22float2(h);
    qnorm = __fadd_ru(qnorm, __fadd_ru(fabsf(q.x), fabsf(q.y)));
    enorm = __fadd_ru(enorm, __fadd_ru(fabsf(sa - q.x), fabsf(sb - q.y)));
    return half_bits(h);
}

__device__ __forceinline__ void store_exact(
    Packed* p, int ic, int oc, const float* v) {
    const int i = ic * CO + oc;
    p->exact0[i] = make_float4(v[0], v[1], v[2], v[3]);
    p->exact1[i] = make_float4(v[4], v[5], v[6], v[7]);
    p->exact8[i] = v[8];
}

__global__ void pack_weights(
    const float* __restrict__ w,
    const float* __restrict__ bias,
    Packed* __restrict__ p) {
    __shared__ float qmax[8], emax[8];
    __shared__ unsigned bmax[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int oc = tid >> 2;
    const int ic = 2 * (tid & 3);
    const float* src = w + (oc * CI + ic) * TAPS;
    unsigned max_param = abs_bits(bias[oc]);
    float qnorm = 0.0f, enorm = 0.0f;
    float raw[4][TAPS];

    #pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const float a = src[tap];
        const float b = src[TAPS + tap];
        const float c = src[8 * TAPS + tap];
        const float d = src[9 * TAPS + tap];
        raw[0][tap] = a;
        raw[1][tap] = b;
        raw[2][tap] = c;
        raw[3][tap] = d;
        max_param = max(max_param, max(max(abs_bits(a), abs_bits(b)),
                                      max(abs_bits(c), abs_bits(d))));
        const unsigned lo = weight_pair(a, b, qnorm, enorm);
        const unsigned hi = weight_pair(c, d, qnorm, enorm);
        p->half_w[(tap * NT + warp) * 32 + lane] = make_uint2(lo, hi);
    }
    store_exact(p, ic,     oc, raw[0]);
    store_exact(p, ic + 1, oc, raw[1]);
    store_exact(p, ic + 8, oc, raw[2]);
    store_exact(p, ic + 9, oc, raw[3]);

    #pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        qnorm = __fadd_ru(qnorm, __shfl_xor_sync(0xffffffffu, qnorm, d, 4));
        enorm = __fadd_ru(enorm, __shfl_xor_sync(0xffffffffu, enorm, d, 4));
    }
    const unsigned q = warp_max(__float_as_uint(qnorm));
    const unsigned e = warp_max(__float_as_uint(enorm));
    const unsigned b = warp_max(abs_bits(bias[oc]));
    const bool bad = __any_sync(
        0xffffffffu, max_param > __float_as_uint(128.0f));
    if (lane == 0) {
        qmax[warp] = __uint_as_float(q);
        emax[warp] = __uint_as_float(e);
        bmax[warp] = b;
    }
    const int invalid = __syncthreads_or(bad);
    if (tid == 0) {
        float wq = 0.0f, we = 0.0f;
        unsigned bm = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            wq = fmaxf(wq, qmax[i]);
            we = fmaxf(we, emax[i]);
            bm = max(bm, bmax[i]);
        }
        p->max_wq_l1 = __fmul_ru(wq, 0x1p-8f);
        p->max_w_error_l1 = __fmul_ru(we, 0x1p-8f);
        p->max_bias = __uint_as_float(bm);
        p->bad = invalid;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool Bounds>
__device__ __forceinline__ void stage_pair(
    const float* xn, int64_t plane, const Geometry& g,
    int by, int bx, int pair, int y, int x,
    unsigned* xh, float* xe, unsigned& max_x, float& max_err) {
    float a = 0.0f, b = 0.0f;
    if (!Bounds || (by + y < g.ih && bx + x < g.iw)) {
        const int64_t i =
            int64_t(2 * pair) * plane + int64_t(by + y) * g.iw + bx + x;
        a = xn[i];
        b = xn[i + plane];
    }
    const int j = 2 * pair * XC + y * XP + x;
    xe[j] = a;
    xe[j + XC] = b;

    // Unsigned absolute-value bits also flag infinities and NaNs.
    max_x = max(max_x, max(abs_bits(a), abs_bits(b)));
    const float sa = a * 0x1p8f;
    const float sb = b * 0x1p8f;
    const __half2 h = __floats2half2_rn(sa, sb);
    const float2 q = __half22float2(h);
    max_err = fmaxf(max_err, fmaxf(fabsf(sa - q.x), fabsf(sb - q.y)));
    xh[y * HR + pair * HP + x] = half_bits(h);
}

template <bool Bounds>
__device__ __forceinline__ void stage_tile(
    const float* xn, int64_t plane, const Geometry& g, int by, int bx,
    unsigned* xh, float* xe, unsigned& max_x, float& max_err) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = (warp >> 1) * 4 + (warp & 1) + 2 * (lane >> 4);
    #pragma unroll 2
    for (int y = 0; y < IR; ++y) {
        stage_pair<Bounds>(xn, plane, g, by, bx, pair, y, lane & 15,
                           xh, xe, max_x, max_err);
    }
    #pragma unroll
    for (int t = tid; t < IR * (CI / 2) * 2; t += THREADS) {
        const int line = t >> 1;
        stage_pair<Bounds>(xn, plane, g, by, bx, line & 7, line >> 3,
                           TX + (t & 1), xh, xe, max_x, max_err);
    }
}

struct Fragment {
    unsigned a0, a1, a2, a3;
};

__device__ __forceinline__ Fragment load_a(const unsigned* p) {
    return {p[0], p[8], p[4 * HP], p[4 * HP + 8]};
}

__device__ __forceinline__ void mma(
    float (&d)[4], const Fragment& a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b.x), "r"(b.y));
}

struct Screen {
    float best;
    unsigned mask;
};

__device__ __forceinline__ void consider(
    Screen& s, float proxy, unsigned bit, float gap) {
    const float delta = __fsub_rn(proxy, s.best);
    const unsigned keep = delta < -gap ? 0u : s.mask;
    s.mask = delta <= gap ? (keep | bit) : keep;
    s.best = fminf(s.best, proxy);
}

__device__ __forceinline__ void screen_row(
    Screen& left, Screen& right, const float (&d)[4],
    float b0, float b1, unsigned bit, float gap) {
    consider(left,  __fmaf_rn(d[0], 0x1p-16f, b0), bit,      gap);
    consider(left,  __fmaf_rn(d[1], 0x1p-16f, b1), bit << 1, gap);
    consider(right, __fmaf_rn(d[2], 0x1p-16f, b0), bit,      gap);
    consider(right, __fmaf_rn(d[3], 0x1p-16f, b1), bit << 1, gap);
}

__device__ __forceinline__ unsigned cull_quad(Screen s, float gap) {
    float low = s.best;
    low = fminf(low, __shfl_xor_sync(0xffffffffu, low, 2, 4));
    low = fminf(low, __shfl_xor_sync(0xffffffffu, low, 1, 4));
    return __fsub_rn(s.best, low) > gap ? 0u : s.mask;
}

__device__ __forceinline__ float screening_gap(
    float x_max, float x_err, const Packed* p) {
    const float wq = p->max_wq_l1;
    const float we = p->max_w_error_l1;

    // x*w - xq*wq = (x-xq)*wq + x*(w-wq).
    const float quant = __fadd_ru(
        __fmul_ru(x_err, wq), __fmul_ru(x_max, we));
    const float magnitude = __fmul_ru(
        __fadd_ru(x_max, x_err), __fadd_ru(wq, we));

    // SM80 accumulation margin for the proxy and the scalar-FMA score.
    // Do not assume that the MMA and scalar accumulators round alike.
    const float round = __fadd_ru(__fmul_ru(magnitude, 0x1p-13f),
                                  __fmul_ru(p->max_bias, 0x1p-22f));
    const float radius = __fadd_ru(__fadd_ru(quant, round), 0x1p-100f);
    return __fmul_ru(2.0f, radius);
}

__device__ __forceinline__ float exact_score(
    const float* x, const Packed* p, const float* bias, int oc) {
    float sum = 0.0f;
    #pragma unroll 2
    for (int ic = 0; ic < CI; ++ic) {
        const int wi = ic * CO + oc;
        const float4 a = __ldg(p->exact0 + wi);
        const float4 b = __ldg(p->exact1 + wi);
        const float c = __ldg(p->exact8 + wi);
        const float* xi = x + ic * XC;
        sum = __fmaf_rn(xi[0],          a.x, sum);
        sum = __fmaf_rn(xi[1],          a.y, sum);
        sum = __fmaf_rn(xi[2],          a.z, sum);
        sum = __fmaf_rn(xi[XP],         a.w, sum);
        sum = __fmaf_rn(xi[XP + 1],     b.x, sum);
        sum = __fmaf_rn(xi[XP + 2],     b.y, sum);
        sum = __fmaf_rn(xi[2 * XP],     b.z, sum);
        sum = __fmaf_rn(xi[2 * XP + 1], b.w, sum);
        sum = __fmaf_rn(xi[2 * XP + 2], c, sum);
    }
    return __fadd_rn(sum, bias[oc]);
}

#endif

template <bool Save>
__global__ __launch_bounds__(THREADS, 4) void screen_and_refine(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const Packed* __restrict__ p,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned xh[IR * HR];
    __shared__ float xe[CI * XC];
    __shared__ float2 xstats[WARPS];
    __shared__ unsigned masks[WARPS][4][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int by = int(blockIdx.y) * TY;
    const int bx = int(blockIdx.x) * TX;
    const int n = blockIdx.z;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const float* xn = x + int64_t(n) * CI * plane;

    unsigned x_max = 0;
    float x_err = 0.0f;
    if (g.ih - by >= IR && g.iw - bx >= TX + 2) {
        stage_tile<false>(xn, plane, g, by, bx, xh, xe, x_max, x_err);
    } else {
        stage_tile<true>(xn, plane, g, by, bx, xh, xe, x_max, x_err);
    }
    const unsigned amax = warp_max(x_max);
    const unsigned emax = warp_max(__float_as_uint(x_err));
    if (lane == 0) {
        xstats[warp] = make_float2(__uint_as_float(amax), __uint_as_float(emax));
    }

    const bool bad = amax > __float_as_uint(128.0f) || (tid == 0 && p->bad);
    const bool unpruned = __syncthreads_or(bad) != 0;
    if (by + warp >= g.oh) return;  // No CTA-wide barriers below this point.

    unsigned mlo = ~0u, mhi = ~0u;
    if (!unpruned) {
        float xmax = 0.0f, err = 0.0f;
        #pragma unroll
        for (int i = 0; i < WARPS; ++i) {
            const float2 v = xstats[i];
            xmax = fmaxf(xmax, v.x);
            err = fmaxf(err, v.y);
        }
        const float gap = screening_gap(xmax, __fmul_ru(err, 0x1p-8f), p);
        Screen p0{CUDART_INF_F, 0}, q0{CUDART_INF_F, 0};
        Screen p1{CUDART_INF_F, 0}, q1{CUDART_INF_F, 0};

        #pragma unroll 1
        for (int panel = 0; panel < NT; panel += PANEL) {
            float acc0[PANEL][4] = {};
            float acc1[PANEL][4] = {};
            #pragma unroll 1
            for (int r = 0; r < 3; ++r) {
                const int arow = (warp + r) * HR + sub * HP + quad;
                const uint2* brow = p->half_w + (3 * r * NT + panel) * 32 + lane;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const Fragment a0 = load_a(xh + arow + s);
                    const Fragment a1 = load_a(xh + arow + s + WARPS * HR);
                    #pragma unroll
                    for (int j = 0; j < PANEL; ++j) {
                        const uint2 b = __ldg(brow + (s * NT + j) * 32);
                        mma(acc0[j], a0, b);
                        mma(acc1[j], a1, b);
                    }
                }
            }

            #pragma unroll
            for (int j = 0; j < PANEL; ++j) {
                const int tile = panel + j;
                const int c = tile * 8 + 2 * sub;
                const float b0 = bias[c];
                const float b1 = bias[c + 1];
                const unsigned bit = 1u << (2 * tile);
                screen_row(p0, q0, acc0[j], b0, b1, bit, gap);
                screen_row(p1, q1, acc1[j], b0, b1, bit, gap);
            }
        }

        // Transpose candidate ownership from four lanes per site to one
        // lane per site. Rotating the writes keeps the reads bank-disjoint.
        masks[warp][0][sub * 8 + quad] = cull_quad(p0, gap);
        masks[warp][1][((sub + 1) & 3) * 8 + quad] = cull_quad(q0, gap);
        masks[warp][2][((sub + 2) & 3) * 8 + quad] = cull_quad(p1, gap);
        masks[warp][3][((sub + 3) & 3) * 8 + quad] = cull_quad(q1, gap);
        __syncwarp();
        const int chunk = lane >> 3;
        const int col = lane & 7;
        const unsigned* row = masks[warp][chunk];
        mlo = row[chunk * 8 + col] |
              (row[((chunk + 1) & 3) * 8 + col] << 16);
        mhi = row[((chunk + 2) & 3) * 8 + col] |
              (row[((chunk + 3) & 3) * 8 + col] << 16);
    }

    const int ly = warp + (lane >> 4) * WARPS;
    const int lx = lane & 15;
    const int oy = by + ly, ox = bx + lx;
    if (oy >= g.oh || ox >= g.ow) return;

    const float* xi = xe + ly * XP + lx;
    float best = CUDART_INF_F;
    int winner = CO;
    while (mlo | mhi) {
        const bool upper = mlo == 0;
        const unsigned m = upper ? mhi : mlo;
        const int bit = __ffs(static_cast<int>(m)) - 1 + (upper ? 32 : 0);
        const unsigned rest = m & (m - 1);
        mlo = upper ? mlo : rest;
        mhi = upper ? rest : mhi;

        const int oc = ((bit & 15) >> 1) * 8 + (bit >> 4) * 2 + (bit & 1);
        const float v = exact_score(xi, p, bias, oc);
        const bool an = isnan(best), bn = isnan(v);
        if ((bn && !an) || v < best ||
            (((an && bn) || v == best) && oc < winner)) {
            best = v;
            winner = oc;
        }
    }

    const int64_t site = (int64_t(n) * g.oh + oy) * g.ow + ox;
    const float t = tanhf(best);
    out[site] = tanhf(t);
    if constexpr (Save) {
        first[site] = t;
        winners[site] = winner;
    }
#endif
}

struct GradGeometry {
    int64_t plane, width;
    int64_t stride_n, stride_y, stride_x;
    bool contiguous;
};

__global__ void seed_grad(
    const float* __restrict__ grad_out,
    const float* __restrict__ out,
    const float* __restrict__ first,
    const int* __restrict__ winners,
    float* __restrict__ grad_conv,
    int64_t count,
    const __grid_constant__ GradGeometry g) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t n = i / g.plane;
        const int64_t s = i - n * g.plane;
        int64_t gi = i;
        if (!g.contiguous) {
            const int64_t y = s / g.width;
            const int64_t x = s - y * g.width;
            gi = n * g.stride_n + y * g.stride_y + x * g.stride_x;
        }
        const float y = out[i];
        const float t = first[i];
        const float dt = grad_out[gi] * __fmaf_rn(-y, y, 1.0f);
        const float dz = dt * __fmaf_rn(-t, t, 1.0f);
        grad_conv[(n * CO + winners[i]) * g.plane + s] = dz;
    }
}

}  // namespace

std::vector<at::Tensor> conv_min_screen(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, bool save) {
    TORCH_CHECK(
        x.is_cuda() && weight.device() == x.device() && bias.device() == x.device(),
        "expected tensors on one CUDA device");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
        bias.scalar_type() == at::kFloat, "expected FP32");
    TORCH_CHECK(
        x.dim() == 4 && x.size(1) == CI && weight.dim() == 4 &&
        weight.size(0) == CO && weight.size(1) == CI &&
        weight.size(2) == 3 && weight.size(3) == 3 &&
        bias.dim() == 1 && bias.size(0) == CO, "unexpected convolution shape");
    TORCH_CHECK(
        x.size(0) <= 65535 && x.size(2) >= 3 && x.size(3) >= 3 &&
        x.size(2) - 2 <= TY * 65535 && x.size(3) <= 2147483647LL - TX,
        "unsupported grid shape");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 8 && props->minor == 0, "expected an SM80 GPU");

    const Geometry g{
        int(x.size(2)), int(x.size(3)), int(x.size(2) - 2), int(x.size(3) - 2)
    };
    const std::vector<int64_t> shape{x.size(0), 1, g.oh, g.ow};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto xc = x.resolve_neg().contiguous();
        const auto wc = weight.resolve_neg().contiguous();
        const auto bc = bias.resolve_neg().contiguous();
        const auto storage = at::empty(
            {static_cast<int64_t>(sizeof(Packed))}, x.options().dtype(at::kByte));
        auto* p = reinterpret_cast<Packed*>(storage.data_ptr<uint8_t>());
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

        pack_weights<<<1, 256, 0, stream>>>(
            wc.data_ptr<float>(), bc.data_ptr<float>(), p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const dim3 grid((g.ow + TX - 1) / TX, (g.oh + TY - 1) / TY, x.size(0));
        if (save) {
            screen_and_refine<true><<<grid, THREADS, 0, stream>>>(
                xc.data_ptr<float>(), bc.data_ptr<float>(), p, out.data_ptr<float>(),
                first.data_ptr<float>(), winners.data_ptr<int>(), g);
        } else {
            screen_and_refine<false><<<grid, THREADS, 0, stream>>>(
                xc.data_ptr<float>(), bc.data_ptr<float>(), p, out.data_ptr<float>(),
                nullptr, nullptr, g);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (save) return {out, first, winners};
    return {out};
}

at::Tensor conv_min_seed_grad(
    const at::Tensor& grad_out, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winners) {
    const c10::cuda::CUDAGuard guard(out.device());
    auto grad = at::zeros({out.size(0), CO, out.size(2), out.size(3)}, out.options());
    if (out.numel() != 0) {
        const auto go = grad_out.resolve_neg();
        const GradGeometry g{
            out.size(2) * out.size(3), out.size(3),
            go.stride(0), go.stride(2), go.stride(3), go.is_contiguous()
        };
        constexpr int threads = 256;
        const int blocks = int(std::min<int64_t>((out.numel() - 1) / threads + 1, 65535));
        const auto stream = c10::cuda::getCurrentCUDAStream(out.get_device()).stream();
        seed_grad<<<blocks, threads, 0, stream>>>(
            go.data_ptr<float>(), out.data_ptr<float>(), first.data_ptr<float>(),
            winners.data_ptr<int>(), grad.data_ptr<float>(), out.numel(), g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return grad;
}
"""

_report = os.environ.get("CONV_MIN_PTXAS_REPORT") == "1"
_ext = load_inline(
    name="conv_min_sm80_screen_refine_fp32_v2",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_screen", "conv_min_seed_grad"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--ftz=false"] + (["-Xptxas=-v"] if _report else []),
    verbose=_report,
)


class _ScreenRefine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        out, first, winners = _ext.conv_min_screen(x, weight, bias, True)
        ctx.save_for_backward(x, weight, out, first, winners)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, out, first, winners = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        grad_conv = _ext.conv_min_seed_grad(grad_out, out, first, winners)

        grad_x = grad_weight = None
        grad_bias = grad_conv.sum(dim=(0, 2, 3)) if need_b else None
        if need_x or need_w:
            grad_x, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_conv, x, weight, None, (1, 1), (0, 0), (1, 1),
                False, (0, 0), 1, (need_x, need_w, False),
            )
        return grad_x, grad_weight, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        c = self.conv
        supported = (
            x.is_cuda and x.ndim == 4 and x.dtype == torch.float32
            and c.weight.device == x.device and c.weight.dtype == torch.float32
            and c.bias is not None and c.bias.device == x.device
            and c.bias.dtype == torch.float32
            and x.shape[1] == 16 and c.weight.shape == (64, 16, 3, 3)
            and c.groups == 1 and c.stride == (1, 1)
            and c.padding == (0, 0) and c.dilation == (1, 1)
            and c.padding_mode == "zeros"
            and x.shape[0] <= 65535
            and 3 <= x.shape[2] <= 8 * 65535 + 2
            and 3 <= x.shape[3] <= 2147483647 - 16
            and torch.cuda.get_device_capability(x.device) == (8, 0)
        )
        if not supported:
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                benchmark_limit=torch.backends.cudnn.benchmark_limit,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ):
                z = c(x)
            return z.min(dim=1 if z.ndim == 4 else 0, keepdim=True).values.tanh().tanh()

        args = (x, c.weight, c.bias)
        if torch.is_grad_enabled() and (
            x.requires_grad or c.weight.requires_grad or c.bias.requires_grad
        ):
            return _ScreenRefine.apply(*args)
        return _ext.conv_min_screen(*args, False)[0]
