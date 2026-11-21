import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> winograd_min_forward(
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
constexpr int kTilesX = 16;
constexpr int kSitesX = 2 * kTilesX;
constexpr int kCoeffs = 16;
constexpr int kChannels = 16;
constexpr int kATile = kChannels * kTilesX;
constexpr int kNTiles = 8;
constexpr int kBStride = 2 * kNTiles * 32;
constexpr int kPacked = kCoeffs * kBStride;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct alignas(8) Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick choose(Pick a, Pick b) {
    const bool an = isnan(a.value), bn = isnan(b.value);
    const bool take = (bn && !an) || b.value < a.value ||
        (((an && bn) || b.value == a.value) && b.channel < a.channel);
    return take ? b : a;
}

template <bool Save>
__device__ __forceinline__ void store_site(
    Pick p, int64_t i, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winners[i] = p.channel;
    }
}

// A thread owns one spatial site. Used for other convolution geometries
// and to repair sites affected by non-finite Winograd arithmetic.
__device__ __noinline__ Pick direct_site(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const Geometry& g, int n, int oy, int ox) {
    const int cin = g.ci / g.groups;
    const int cout = g.co / g.groups;
    const int64_t plane = int64_t(g.ih) * g.iw;
    const int64_t filter_plane = int64_t(g.kh) * g.kw;
    const int64_t y0 = int64_t(oy) * g.sy - g.py;
    const int64_t x0 = int64_t(ox) * g.sx - g.px;
    Pick best{CUDART_INF_F, 0x7fffffff};

    for (int oc = 0; oc < g.co; ++oc) {
        const int c0 = (oc / cout) * cin;
        const float* image = x + (int64_t(n) * g.ci + c0) * plane;
        const float* filter = w + int64_t(oc) * cin * filter_plane;
        float v = 0.0f;
        for (int ic = 0; ic < cin; ++ic) {
            for (int r = 0; r < g.kh; ++r) {
                const int64_t iy = y0 + int64_t(r) * g.dy;
                if (iy < 0 || iy >= g.ih) continue;
                for (int s = 0; s < g.kw; ++s) {
                    const int64_t ix = x0 + int64_t(s) * g.dx;
                    if (ix >= 0 && ix < g.iw) {
                        v = __fmaf_rn(
                            image[int64_t(ic) * plane + iy * g.iw + ix],
                            filter[int64_t(ic) * filter_plane +
                                   int64_t(r) * g.kw + s],
                            v);
                    }
                }
            }
        }
        best = choose(best, {__fadd_rn(v, bias[oc]), oc});
    }
    return best;
}

template <bool Save>
__global__ void direct_sites(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    Geometry g) {
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t count = int64_t(g.n) * plane;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int n = i / plane;
        const int64_t p = i - int64_t(n) * plane;
        const int oy = p / g.ow;
        const int ox = p - int64_t(oy) * g.ow;
        store_site<Save>(direct_site(x, w, bias, g, n, oy, ox),
                         i, out, first, winners);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned tf32(float x) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ uint2 split_tf32(float x) {
    const unsigned h = tf32(x);
    return make_uint2(h, tf32(__fsub_rn(x, __uint_as_float(h))));
}

__device__ __forceinline__ void mma(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One row of G * filter * G^T.
__device__ __forceinline__ float4 filter_row(const float* f, int r) {
    float a, b, c;
    if (r == 0 || r == 3) {
        const float* p = f + (r == 0 ? 0 : 6);
        a = p[0];
        b = p[1];
        c = p[2];
    } else if (r == 1) {
        a = 0.5f * ((f[0] + f[3]) + f[6]);
        b = 0.5f * ((f[1] + f[4]) + f[7]);
        c = 0.5f * ((f[2] + f[5]) + f[8]);
    } else {
        a = 0.5f * ((f[0] - f[3]) + f[6]);
        b = 0.5f * ((f[1] - f[4]) + f[7]);
        c = 0.5f * ((f[2] - f[5]) + f[8]);
    }
    return make_float4(a, 0.5f * ((a + b) + c),
                       0.5f * ((a - b) + c), c);
}

__device__ __forceinline__ uint4 pack_pair(float x, float y) {
    const uint2 a = split_tf32(x);
    const uint2 b = split_tf32(y);
    return make_uint4(a.x, b.x, a.y, b.y);
}

#endif

__global__ void transform_filters(
    const float* __restrict__ weight, uint4* __restrict__ packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / kBStride;
    const int reg = i % kBStride;
    const int lane = reg & 31;
    const int j = (reg >> 5) & 7;
    const int k = reg >> 8;
    const int oc = j * 8 + (lane >> 2);
    const int ic = k * 8 + (lane & 3);

    const float* f = weight + (oc * kChannels + ic) * 9;
    const float4 a = filter_row(f, r);
    const float4 b = filter_row(f + 4 * 9, r);
    uint4* dst = packed + (4 * r) * kBStride + reg;
    dst[0 * kBStride] = pack_pair(a.x, b.x);
    dst[1 * kBStride] = pack_pair(a.y, b.y);
    dst[2 * kBStride] = pack_pair(a.z, b.z);
    dst[3 * kBStride] = pack_pair(a.w, b.w);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool Vec>
__device__ __forceinline__ float4 full_row(const float* p) {
    if constexpr (Vec) {
        const float2* q = reinterpret_cast<const float2*>(p);
        const float2 a = q[0], b = q[1];
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return make_float4(p[0], p[1], p[2], p[3]);
    }
}

template <bool Vec>
__device__ __forceinline__ float4 edge_row(
    const float* image, int y, int x, int ih, int iw) {
    if (y >= ih || x >= iw) return make_float4(0, 0, 0, 0);
    const float* p = image + int64_t(y) * iw + x;
    if constexpr (Vec) {
        // Even row pitch and tile origin, with an aligned image base.
        const float2* q = reinterpret_cast<const float2*>(p);
        const float2 a = q[0];
        const float2 b = x + 2 < iw ? q[1] : make_float2(0, 0);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return make_float4(p[0], x + 1 < iw ? p[1] : 0.0f,
                           x + 2 < iw ? p[2] : 0.0f,
                           x + 3 < iw ? p[3] : 0.0f);
    }
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
}

__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return make_float4(a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w);
}

// Store high and residual together. For each half warp loading an A
// fragment, the XOR maps the 16 uint2 reads onto distinct bank pairs.
// For a producer half warp it just permutes 16 consecutive stores.
__device__ __forceinline__ int a_index(int ic, int tile) {
    return ic * kTilesX + (tile ^ ((ic & 3) * 4));
}

template <bool Vec>
__device__ __forceinline__ void transform_input(
    const float* image, uint2* a_sh, int pos,
    int y, int x, int ih, int iw, bool interior) {
    float4 a, b, c, d;
    if (interior) {
        const float* p = image + int64_t(y) * iw + x;
        a = full_row<Vec>(p);
        b = full_row<Vec>(p + iw);
        c = full_row<Vec>(p + int64_t(2) * iw);
        d = full_row<Vec>(p + int64_t(3) * iw);
    } else {
        a = edge_row<Vec>(image, y,     x, ih, iw);
        b = edge_row<Vec>(image, y + 1, x, ih, iw);
        c = edge_row<Vec>(image, y + 2, x, ih, iw);
        d = edge_row<Vec>(image, y + 3, x, ih, iw);
    }

    // B^T * patch * B.
    const float4 rows[4] = {sub4(a,c), add4(b,c), sub4(c,b), sub4(b,d)};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = rows[r];
        uint2* dst = a_sh + (4 * r) * kATile + pos;
        dst[0 * kATile] = split_tf32(v.x - v.z);
        dst[1 * kATile] = split_tf32(v.y + v.z);
        dst[2 * kATile] = split_tf32(v.z - v.y);
        dst[3 * kATile] = split_tf32(v.y - v.w);
    }
}

// One warp computes 16 spatial tiles by 16 output channels for a
// transform coefficient. K=16 uses two m16n8k8 steps per channel tile.
__device__ __forceinline__ void domain_product(
    const uint2* a_sh, const uint4* packed,
    int f, int warp, int lane, float (&out)[2][4]) {
    const uint2* a = a_sh + f * kATile;
    const uint4* b = packed + f * kBStride + 2 * warp * 32 + lane;
    const int tile = lane >> 2;
    const int sub = lane & 3;
    float main[2][4] = {};
    float correction[2][4] = {};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = a_index(8 * k + sub, tile);
        const uint2 a0 = a[i];
        const uint2 a1 = a[i ^ 8];
        const uint2 a2 = a[i + 4 * kTilesX];
        const uint2 a3 = a[(i ^ 8) + 4 * kTilesX];

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 v = __ldg(b + (k * kNTiles + j) * 32);
            mma(main[j],       a0.x, a1.x, a2.x, a3.x, v.x, v.y);
            mma(correction[j], a0.x, a1.x, a2.x, a3.x, v.z, v.w);
            mma(correction[j], a0.y, a1.y, a2.y, a3.y, v.x, v.y);
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            out[j][e] = main[j][e] + correction[j][e];
    }
}

__device__ __forceinline__ Pick quad_min(Pick p) {
    #pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        const Pick q{
            __shfl_down_sync(0xffffffffu, p.value, d, 4),
            __shfl_down_sync(0xffffffffu, p.channel, d, 4)
        };
        p = choose(p, q);
    }
    return p;
}

#endif

template <bool Vec, bool Save>
__global__ __launch_bounds__(kThreads, 4) void winograd_sites(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const uint4* __restrict__ packed,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint2 a_sh[kCoeffs * kATile];
    __shared__ Pick partial[4][2 * kSitesX];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = tid & 15;
    const int n = blockIdx.z;
    const int y = 2 * blockIdx.y;
    const int xbase = kSitesX * blockIdx.x;
    const int in_x = xbase + 2 * tile;
    const bool interior = y + 3 < g.ih && xbase + kSitesX + 1 < g.iw;

    // Each thread transforms two patches, one per input channel.
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int ic = (tid >> 4) + 8 * part;
        const float* image = x + (int64_t(n) * kChannels + ic) * g.ih * g.iw;
        transform_input<Vec>(image, a_sh, a_index(ic, tile),
                             y, in_x, g.ih, g.iw, interior);
    }
    __syncthreads();

    // Stream one transform row at a time through A^T * M * A.
    // A full CTA executes 4 warps * 16 coefficients * 2 K steps *
    // 2 channel tiles * 3 compensated products = 768 warp MMAs.
    float spatial[4][2][4] = {};
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        float left[2][4], right[2][4], m[2][4];
        domain_product(a_sh, packed, 4 * r,     warp, lane, left);
        domain_product(a_sh, packed, 4 * r + 1, warp, lane, right);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) left[j][e] += right[j][e];
        }
        domain_product(a_sh, packed, 4 * r + 2, warp, lane, m);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                left[j][e] += m[j][e];
                right[j][e] -= m[j][e];
            }
        }
        domain_product(a_sh, packed, 4 * r + 3, warp, lane, m);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                right[j][e] -= m[j][e];
                if (r < 3) {
                    spatial[0][j][e] += left[j][e];
                    spatial[1][j][e] += right[j][e];
                }
                if (r == 1) {
                    spatial[2][j][e] = left[j][e];
                    spatial[3][j][e] = right[j][e];
                } else if (r > 1) {
                    spatial[2][j][e] -= left[j][e];
                    spatial[3][j][e] -= right[j][e];
                }
            }
        }
    }

    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int c = 16 * warp + 2 * sub;
    const float b00 = bias[c],     b01 = bias[c + 1];
    const float b10 = bias[c + 8], b11 = bias[c + 9];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        Pick p = choose({spatial[s][0][0] + b00, c},
                        {spatial[s][0][1] + b01, c + 1});
        p = choose(p, {spatial[s][1][0] + b10, c + 8});
        p = quad_min(choose(p, {spatial[s][1][1] + b11, c + 9}));

        Pick q = choose({spatial[s][0][2] + b00, c},
                        {spatial[s][0][3] + b01, c + 1});
        q = choose(q, {spatial[s][1][2] + b10, c + 8});
        q = quad_min(choose(q, {spatial[s][1][3] + b11, c + 9}));

        if (sub == 0) {
            const int i = (s >> 1) * kSitesX + 2 * quad + (s & 1);
            partial[warp][i] = p;
            partial[warp][i + 16] = q;
        }
    }
    __syncthreads();

    if (tid < 2 * kSitesX) {
        const int oy = y + tid / kSitesX;
        const int ox = xbase + tid % kSitesX;
        if (oy < g.oh && ox < g.ow) {
            Pick p = choose(choose(partial[0][tid], partial[1][tid]),
                            choose(partial[2][tid], partial[3][tid]));
            // An exceptional operand can contaminate neighboring outputs
            // through the transform. Evaluate affected sites directly.
            if (!isfinite(p.value)) p = direct_site(x, w, bias, g, n, oy, ox);
            const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
            store_site<Save>(p, i, out, first, winners);
        }
    }
#endif
}

template <bool Save>
void launch_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& out, at::Tensor& first, at::Tensor& winners,
    Geometry g, bool winograd, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    if (winograd) {
        auto buf = at::empty({kPacked, 4}, x.options().dtype(at::kInt));
        auto* packed = reinterpret_cast<uint4*>(buf.data_ptr<int>());
        // Repack on the caller's stream so parameter updates are visible.
        transform_filters<<<4 * kBStride / kThreads, kThreads, 0, stream>>>(
            wp, packed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid((g.ow + kSitesX - 1) / kSitesX, (g.oh + 1) / 2, g.n);
        const bool vec = (g.iw & 1) == 0 &&
                         (reinterpret_cast<std::uintptr_t>(xp) & 7) == 0;
        if (vec) {
            winograd_sites<true, Save><<<grid, kThreads, 0, stream>>>(
                xp, wp, bp, packed, op, fp, ip, g);
        } else {
            winograd_sites<false, Save><<<grid, kThreads, 0, stream>>>(
                xp, wp, bp, packed, op, fp, ip, g);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = int(std::min<int64_t>(
            (out.numel() - 1) / kThreads + 1, 65535));
        direct_sites<Save><<<blocks, kThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace

std::vector<at::Tensor> winograd_min_forward(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups, bool save) {
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() &&
                bias.device() == x.device(), "expected tensors on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "expected two spatial convolution parameters");

    constexpr int64_t imax = std::numeric_limits<int>::max();
    for (auto d : x.sizes()) TORCH_CHECK(d <= imax, "input dimension too large");
    for (auto d : weight.sizes()) TORCH_CHECK(d <= imax, "weight dimension too large");
    for (int j = 0; j < 2; ++j) {
        TORCH_CHECK(stride[j] > 0 && stride[j] <= imax &&
                    dilation[j] > 0 && dilation[j] <= imax &&
                    padding[j] >= 0 && padding[j] <= imax,
                    "invalid convolution geometry");
    }
    TORCH_CHECK(groups > 0 && groups <= imax && x.size(1) > 0 &&
                weight.size(0) > 0 && x.size(1) == weight.size(1) * groups &&
                weight.size(0) % groups == 0 && bias.size(0) == weight.size(0),
                "invalid convolution channels");
    TORCH_CHECK(x.size(2) > 0 && x.size(3) > 0 &&
                weight.size(2) > 0 && weight.size(3) > 0,
                "empty spatial dimension");

    const int64_t nh = x.size(2) + 2 * padding[0] -
                       dilation[0] * (weight.size(2) - 1) - 1;
    const int64_t nw = x.size(3) + 2 * padding[1] -
                       dilation[1] * (weight.size(3) - 1) - 1;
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
    const std::vector<int64_t> shape{x.size(0), 1, oh, ow};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel()) {
        const bool winograd =
            g.ci == 16 && g.co == 64 && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && (oh + 1) / 2 <= 65535 && ow <= imax - kSitesX &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;

        const auto xc = x.contiguous();
        const auto wc = weight.contiguous();
        const auto bc = bias.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        if (save) {
            launch_forward<true>(xc, wc, bc, out, first, winners, g, winograd, stream);
        } else {
            launch_forward<false>(xc, wc, bc, out, first, winners, g, winograd, stream);
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""


_ext = load_inline(
    name="fused_winograd23_min_tanh_split_pairs",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["winograd_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class _WinogradMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winners = _ext.winograd_min_forward(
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
            return _WinogradMinTanh.apply(*args)
        return _ext.winograd_min_forward(*args, False)[0]


if __name__ == "__main__":
    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    with torch.inference_mode():
        # The accumulation order changes. Near ties can select different
        # winners even when the forward values pass the FP32 comparison.
        with torch.backends.cudnn.flags(allow_tf32=False):
            expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected

        for _ in range(8):
            model(x)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        iterations = 30
        start.record()
        for _ in range(iterations):
            model(x)
        stop.record()
        stop.synchronize()
        print(f"Winograd (including filter transform): "
              f"{start.elapsed_time(stop) / iterations:.3f} ms/forward")
