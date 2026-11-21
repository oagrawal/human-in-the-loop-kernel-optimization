import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> conv_min_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save);
"""


_CUDA = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace {

constexpr int Threads = 128;
constexpr int Warps = Threads / 32;
constexpr int TileX = 16;
constexpr int TileY = 2 * Warps;
constexpr int Pairs = 8;
constexpr int Pitch = 24;
constexpr int Lines = (TileY + 2) * Pairs;
constexpr int Taps = 9;

constexpr int LtK = Taps * 16;
constexpr int LtRows = 128;  // 64 main rows, followed by 64 correction rows.
constexpr int SitesPerTile = TileX * TileY;
constexpr int ChunkTiles = 1024;
constexpr size_t LtWorkspace = 8 * 1024 * 1024;

struct Geo {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

// A NaN wins over any number. Ties use the lowest channel index.
__device__ __forceinline__ Pick merge(Pick a, Pick b) {
    const bool an = isnan(a.value), bn = isnan(b.value);
    return ((bn && !an) || b.value < a.value ||
            (((an && bn) || b.value == a.value) && b.channel < a.channel))
        ? b : a;
}

// Candidates within each lane arrive in increasing channel order.
__device__ __forceinline__ void update(Pick& a, float v, int c) {
    if (!(v >= a.value) && !isnan(a.value))
        a = Pick{v, c};
}

template<int Width>
__device__ __forceinline__ Pick reduce_min(Pick p) {
    #pragma unroll
    for (int d = Width / 2; d > 0; d /= 2) {
        const Pick q{
            __shfl_down_sync(0xffffffffu, p.value, d, Width),
            __shfl_down_sync(0xffffffffu, p.channel, d, Width)
        };
        p = merge(p, q);
    }
    return p;
}

template<bool Save>
__device__ __forceinline__ void store(
    Pick p, int64_t i, float* out, float* first, int* winner) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winner[i] = p.channel;
    }
}

__device__ __forceinline__ float direct_channel(
    const float* x, const float* w, const Geo& g,
    int n, int oy, int ox, int oc) {
    const int cin = g.ci / g.groups;
    const int cbase = (oc / (g.co / g.groups)) * cin;
    const int64_t y0 = int64_t(oy) * g.sy - g.py;
    const int64_t x0 = int64_t(ox) * g.sx - g.px;
    const int64_t fplane = int64_t(g.kh) * g.kw;
    const int64_t iplane = int64_t(g.ih) * g.iw;
    float sum = 0.0f;

    for (int ic = 0; ic < cin; ++ic) {
        const float* im = x + (int64_t(n) * g.ci + cbase + ic) * iplane;
        const float* f = w + (int64_t(oc) * cin + ic) * fplane;
        for (int r = 0; r < g.kh; ++r) {
            const int64_t iy = y0 + int64_t(r) * g.dy;
            if (iy < 0 || iy >= g.ih) continue;
            for (int s = 0; s < g.kw; ++s) {
                const int64_t ix = x0 + int64_t(s) * g.dx;
                if (ix >= 0 && ix < g.iw) {
                    sum = __fmaf_rn(im[iy * g.iw + ix],
                                    f[int64_t(r) * g.kw + s], sum);
                }
            }
        }
    }
    return sum;
}

__device__ __forceinline__ Pick direct_warp(
    const float* x, const float* w, const float* b,
    const Geo& g, int n, int oy, int ox) {
    const int lane = threadIdx.x & 31;
    Pick p{CUDART_INF_F, lane < g.co ? lane : INT_MAX};
    for (int64_t oc = lane; oc < g.co; oc += 32) {
        const float v = __fadd_rn(
            direct_channel(x, w, g, n, oy, ox, int(oc)), b[oc]);
        update(p, v, int(oc));
    }
    return reduce_min<32>(p);
}

template<bool Save>
__global__ void direct_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winner, Geo g) {
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t sites = int64_t(g.n) * plane;
    for (int64_t i = int64_t(blockIdx.x) * Warps + (threadIdx.x >> 5);
         i < sites; i += int64_t(gridDim.x) * Warps) {
        const int n = int(i / plane);
        const int64_t s = i - int64_t(n) * plane;
        const int oy = int(s / g.ow);
        const int ox = int(s - int64_t(oy) * g.ow);
        const Pick p = direct_warp(x, w, b, g, n, oy, ox);
        if ((threadIdx.x & 31) == 0)
            store<Save>(p, i, out, first, winner);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct HalfPair {
    unsigned hi, lo;
};

__device__ __forceinline__ unsigned bits(__half2 h) {
    const __half2_raw raw = h;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

// Represent Scale * v as hi + lo / 2048.
template<int Scale>
__device__ __forceinline__ HalfPair encode(float a, float b, bool& bad) {
    constexpr float limit = 65504.0f / Scale;
    bad |= !(fabsf(a) <= limit) | !(fabsf(b) <= limit);
    a = __fmul_rn(a, float(Scale));
    b = __fmul_rn(b, float(Scale));
    const __half2 h = __floats2half2_rn(a, b);
    const float2 hf = __half22float2(h);
    const __half2 l = __floats2half2_rn(
        __fmul_rn(__fsub_rn(a, hf.x), 2048.0f),
        __fmul_rn(__fsub_rn(b, hf.y), 2048.0f));
    return {bits(h), bits(l)};
}

__device__ __forceinline__ float finish(float main, float corr, float b) {
    // Undo the residual scale, then the operand scales (16 * 128).
    return __fmaf_rn(__fmaf_rn(corr, 0x1p-11f, main), 0x1p-11f, b);
}

template<bool Save>
__device__ __noinline__ void direct_tile(
    const float* x, const float* w, const float* b,
    float* out, float* first, int* winner,
    const Geo& g, int n, int by, int bx) {
    const int lane = threadIdx.x & 31;
    for (int s = threadIdx.x >> 5; s < TileX * TileY; s += Warps) {
        const int oy = by + s / TileX;
        const int ox = bx + s % TileX;
        if (oy < g.oh && ox < g.ow) {
            const Pick p = direct_warp(x, w, b, g, n, oy, ox);
            if (lane == 0) {
                store<Save>(p, (int64_t(n) * g.oh + oy) * g.ow + ox,
                            out, first, winner);
            }
        }
    }
}

#endif

__device__ __forceinline__ void decode_tile(
    int64_t tile, int tx, int ty, int& n, int& by, int& bx) {
    const int64_t per_image = int64_t(tx) * ty;
    n = int(tile / per_image);
    const int64_t t = tile - int64_t(n) * per_image;
    by = int(t / tx) * TileY;
    bx = int(t % tx) * TileX;
}

__global__ void pack_lt_weights(
    const float* __restrict__ w, uint16_t* __restrict__ a,
    int* __restrict__ bad_tap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tap = blockIdx.x;
    bool bad = false;

    // Column-major 128 x 288: [W_hi, 0; W_lo, W_hi].
    for (int i = threadIdx.x; i < 64 * Pairs; i += Threads) {
        const int oc = i & 63;
        const int ic = 2 * (i >> 6);
        const float* f = w + (oc * 16 + ic) * Taps + tap;
        const HalfPair h = encode<128>(f[0], f[Taps], bad);
        const int k = tap * 16 + ic;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint16_t hi = uint16_t(h.hi >> (16 * j));
            const uint16_t lo = uint16_t(h.lo >> (16 * j));
            const int q = (k + j) * LtRows + oc;
            a[q] = hi;
            a[q + 64] = lo;
            a[q + LtK * LtRows] = 0;
            a[q + LtK * LtRows + 64] = hi;
        }
    }
    const int any_bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) bad_tap[tap] = any_bad;
#endif
}

__global__ void pack_lt_patches(
    const float* __restrict__ x, uint16_t* __restrict__ patches,
    int* __restrict__ bad_tile, Geo g,
    int64_t tile_start, int tx, int ty, int sites) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned hi[Lines * Pitch];
    __shared__ unsigned lo[Lines * Pitch];

    int n, by, bx;
    decode_tile(tile_start + blockIdx.x, tx, ty, n, by, bx);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    bool bad = false;

    // Encode each activation in the haloed tile once, then reuse it.
    if (lane < TileX + 2) {
        const int ix = bx + lane;
        const int64_t plane = int64_t(g.ih) * g.iw;
        const int64_t cbase = (int64_t(n) * 16 + 2 * warp) * plane;
        #pragma unroll 1
        for (int r = 0; r < TileY + 2; ++r) {
            const int iy = by + r;
            float a0 = 0.0f, a1 = 0.0f, a8 = 0.0f, a9 = 0.0f;
            if (iy < g.ih && ix < g.iw) {
                const float* p = x + cbase + int64_t(iy) * g.iw + ix;
                a0 = p[0];
                a1 = p[plane];
                a8 = p[8 * plane];
                a9 = p[9 * plane];
            }
            const HalfPair h0 = encode<16>(a0, a1, bad);
            const HalfPair h1 = encode<16>(a8, a9, bad);
            const int i = (r * Pairs + warp) * Pitch + lane;
            hi[i] = h0.hi;
            lo[i] = h0.lo;
            hi[i + 4 * Pitch] = h1.hi;
            lo[i + 4 * Pitch] = h1.lo;
        }
    }

    const int any_bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) bad_tile[blockIdx.x] = any_bad;

    // Column-major sites x 288, transposed in GEMM. Neighboring lanes
    // write neighboring sites at each k.
    const int ly = threadIdx.x / TileX;
    const int lx = threadIdx.x % TileX;
    uint16_t* dst = patches + blockIdx.x * SitesPerTile + threadIdx.x;
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            #pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                const int i = ((ly + r) * Pairs + p) * Pitch + lx + s;
                const int k = (3 * r + s) * 16 + 2 * p;
                const unsigned h = hi[i], l = lo[i];
                dst[k * sites] = uint16_t(h);
                dst[(k + 1) * sites] = uint16_t(h >> 16);
                dst[(k + LtK) * sites] = uint16_t(l);
                dst[(k + LtK + 1) * sites] = uint16_t(l >> 16);
            }
        }
    }
#endif
}

template<bool Save>
__global__ void finish_lt(
    const float* __restrict__ d, const float* __restrict__ x,
    const float* __restrict__ w, const float* __restrict__ b,
    const int* __restrict__ bad_tile, const int* __restrict__ bad_tap,
    float* __restrict__ out, float* __restrict__ first,
    int* __restrict__ winner, Geo g, int64_t tile_start, int tx, int ty) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n, by, bx;
    decode_tile(tile_start + blockIdx.x, tx, ty, n, by, bx);
    const bool bad =
        (threadIdx.x == 0 && bad_tile[blockIdx.x] != 0) ||
        (threadIdx.x < Taps && bad_tap[threadIdx.x] != 0);
    if (__syncthreads_or(bad)) {
        direct_tile<Save>(x, w, b, out, first, winner, g, n, by, bx);
        return;
    }

    const int lane = threadIdx.x & 31;
    for (int s = threadIdx.x >> 5; s < SitesPerTile; s += Warps) {
        const int oy = by + s / TileX, ox = bx + s % TileX;
        if (oy >= g.oh || ox >= g.ow) continue;

        const float* v = d + (blockIdx.x * SitesPerTile + s) * LtRows;
        Pick p{CUDART_INF_F, lane};
        update(p, finish(v[lane], v[64 + lane], b[lane]), lane);
        update(p, finish(v[32 + lane], v[96 + lane], b[32 + lane]),
               32 + lane);
        p = reduce_min<32>(p);
        if (lane == 0)
            store<Save>(p, (int64_t(n) * g.oh + oy) * g.ow + ox,
                        out, first, winner);
    }
#endif
}

struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};

    ~LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

const LtPlan& get_lt_plan(cublasLtHandle_t handle, int device, int sites) {
    // Cache descriptors and algorithm choices, never tensor data.
    static std::mutex mutex;
    static std::map<std::pair<int, int>, std::unique_ptr<LtPlan>> plans;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(device, sites);
    const auto it = plans.find(key);
    if (it != plans.end()) return *it->second;

    auto p = std::make_unique<LtPlan>();
    TORCH_CUDABLAS_CHECK(cublasLtMatmulDescCreate(
        &p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_b = CUBLAS_OP_T;
    TORCH_CUDABLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p->op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(
        &p->a, CUDA_R_16F, LtRows, 2 * LtK, LtRows));
    TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(
        &p->b, CUDA_R_16F, sites, 2 * LtK, sites));
    TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(
        &p->d, CUDA_R_32F, LtRows, sites, LtRows));
    TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &LtWorkspace, sizeof(LtWorkspace)));

    cublasLtMatmulHeuristicResult_t result{};
    int count = 0;
    TORCH_CUDABLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle, p->op, p->a, p->b, p->d, p->d, p->pref,
        1, &result, &count));
    TORCH_CHECK(count == 1 && result.state == CUBLAS_STATUS_SUCCESS,
                "no cuBLASLt algorithm for the packed convolution");
    p->algo = result.algo;
    return *plans.emplace(key, std::move(p)).first->second;
}

template<bool Save>
void launch(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
    at::Tensor& out, at::Tensor& first, at::Tensor& winner, Geo g,
    bool tiled, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = w.data_ptr<float>();
    const float* bp = b.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winner.data_ptr<int>() : nullptr;

    if (!tiled) {
        const int blocks = int(std::min<int64_t>(
            (out.numel() - 1) / Warps + 1, 65535));
        direct_conv<Save><<<blocks, Threads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const int tx = (g.ow - 1) / TileX + 1;
    const int ty = (g.oh - 1) / TileY + 1;
    const int64_t tiles = int64_t(tx) * ty * g.n;
    const int cap = int(std::min<int64_t>(tiles, ChunkTiles));
    const int cap_sites = cap * SitesPerTile;
    const auto half_opts = x.options().dtype(at::kHalf);

    auto a = at::empty({LtRows, 2 * LtK}, half_opts);
    auto patches = at::empty({cap_sites, 2 * LtK}, half_opts);
    auto d = at::empty({cap_sites, LtRows}, x.options());
    auto flags = at::empty({Taps + cap}, x.options().dtype(at::kInt));
    auto workspace = at::empty(
        {int64_t(LtWorkspace)}, x.options().dtype(at::kByte));

    auto* ap = reinterpret_cast<uint16_t*>(a.data_ptr<at::Half>());
    auto* pp = reinterpret_cast<uint16_t*>(patches.data_ptr<at::Half>());
    auto* dp = d.data_ptr<float>();
    auto* bad_tap = flags.data_ptr<int>();
    auto* bad_tile = bad_tap + Taps;

    pack_lt_weights<<<Taps, Threads, 0, stream>>>(wp, ap, bad_tap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const auto handle = at::cuda::getCurrentCUDABlasLtHandle();
    const float alpha = 1.0f, beta = 0.0f;
    for (int64_t base = 0; base < tiles; base += cap) {
        const int count = int(std::min<int64_t>(cap, tiles - base));
        const int sites = count * SitesPerTile;
        const auto& plan = get_lt_plan(handle, x.get_device(), sites);

        pack_lt_patches<<<count, Threads, 0, stream>>>(
            xp, pp, bad_tile, g, base, tx, ty, sites);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        TORCH_CUDABLAS_CHECK(cublasLtMatmul(
            handle, plan.op, &alpha, ap, plan.a, pp, plan.b,
            &beta, dp, plan.d, dp, plan.d, &plan.algo,
            workspace.data_ptr(), LtWorkspace, stream));

        finish_lt<Save><<<count, Threads, 0, stream>>>(
            dp, xp, wp, bp, bad_tile, bad_tap, op, fp, ip, g, base, tx, ty);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

std::vector<at::Tensor> conv_min_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save) {
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() && b.device() == x.device(),
                "expected tensors on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat &&
                b.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && w.dim() == 4 && b.dim() == 1, "invalid shapes");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "invalid convolution geometry");
    for (const auto d : x.sizes()) TORCH_CHECK(d <= INT_MAX, "input dimension too large");
    for (const auto d : w.sizes()) TORCH_CHECK(d <= INT_MAX, "weight dimension too large");
    TORCH_CHECK(groups > 0 && groups <= INT_MAX && x.size(1) > 0 &&
                w.size(0) > 0 && w.size(1) * groups == x.size(1) &&
                w.size(0) % groups == 0 && b.size(0) == w.size(0),
                "invalid convolution channels");

    int64_t os[2];
    for (int i = 0; i < 2; ++i) {
        TORCH_CHECK(stride[i] > 0 && stride[i] <= INT_MAX &&
                    padding[i] >= 0 && padding[i] <= INT_MAX &&
                    dilation[i] > 0 && dilation[i] <= INT_MAX &&
                    x.size(i + 2) > 0 && w.size(i + 2) > 0,
                    "invalid convolution geometry");
        const int64_t z = x.size(i + 2) + 2 * padding[i] -
                          dilation[i] * (w.size(i + 2) - 1) - 1;
        TORCH_CHECK(z >= 0, "kernel exceeds padded input");
        os[i] = z / stride[i] + 1;
        TORCH_CHECK(os[i] <= INT_MAX, "output dimension too large");
    }

    const Geo g{
        int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3)),
        int(w.size(0)), int(w.size(2)), int(w.size(3)), int(os[0]), int(os[1]),
        int(stride[0]), int(stride[1]), int(padding[0]), int(padding[1]),
        int(dilation[0]), int(dilation[1]), int(groups)
    };

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {x.size(0), int64_t(1), os[0], os[1]};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winner;
    if (save) {
        first = at::empty(shape, x.options());
        winner = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const bool tiled =
            g.ci == 16 && g.co == 64 && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && g.oh <= 65535 && g.ow <= INT_MAX - TileX &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;

        const auto xc = x.contiguous(), wc = w.contiguous(), bc = b.contiguous();
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        if (save)
            launch<true>(xc, wc, bc, out, first, winner, g, tiled, stream);
        else
            launch<false>(xc, wc, bc, out, first, winner, g, tiled, stream);
    }
    if (save) return {out, first, winner};
    return {out};
}
"""


# A100 validation was not run here. Warm up full and tail chunk sizes before
# timing the complete forward path, including packing and reduction.
_ext = load_inline(
    name="conv_min_tanh_cublaslt_compensated",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, stride, padding, dilation, groups):
        out, first, winner = _ext.conv_min_forward(
            x, w, b, stride, padding, dilation, groups, True
        )
        ctx.save_for_backward(x, w, out, first, winner)
        ctx.geometry = (stride, padding, dilation, groups)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, w, out, first, winner = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.geometry
        need_x, need_w, need_b = ctx.needs_input_grad[:3]

        grad = torch.ops.aten.tanh_backward.default(grad_out, out)
        grad = torch.ops.aten.tanh_backward.default(grad, first)
        grad_conv = grad.new_zeros((x.shape[0], w.shape[0], *out.shape[2:]))
        grad_conv.scatter_(1, winner.to(torch.int64), grad)
        grad_b = grad_conv.sum(dim=(0, 2, 3)) if need_b else None

        grad_x = grad_w = None
        if need_x or need_w:
            grad_x, grad_w, _ = torch.ops.aten.convolution_backward.default(
                grad_conv,
                x,
                w,
                None,
                stride,
                padding,
                dilation,
                False,
                (0, 0),
                groups,
                (need_x, need_w, False),
            )
        return grad_x, grad_w, grad_b, None, None, None, None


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
        return _ext.conv_min_forward(*args, False)[0]
