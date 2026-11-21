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
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int Threads = 128;
constexpr int Warps = Threads / 32;
constexpr int TileX = 16;
constexpr int TileY = 2 * Warps;
constexpr int PairGroups = 4;
constexpr int Pitch = TileX + 2;  // Measured in uint4 records.
constexpr int Lines = (TileY + 2) * PairGroups;
constexpr int NTiles = 8;
constexpr int Panel = 4;
constexpr int Taps = 9;
constexpr int PackN = Taps * NTiles * 32;

struct Geo {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

// NaNs take precedence. Equal values (including two NaNs) use the first index.
__device__ __forceinline__ Pick merge(Pick a, Pick b) {
    const bool an = isnan(a.value), bn = isnan(b.value);
    return ((bn && !an) || b.value < a.value ||
            (((an && bn) || b.value == a.value) && b.channel < a.channel))
        ? b : a;
}

// Within a lane, candidates arrive in increasing channel order.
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

// Represent scale*v as hi + lo/2048. Scaling the residual before
// conversion retains information that an unscaled half residual would lose.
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

struct AFrag {
    unsigned a0, a1, a2, a3;
};

struct AFragments {
    AFrag hi, lo;
};

// Explicit vector PTX prevents the CUDA front end from scalarizing the
// activation accesses. Every record is naturally aligned to 16 bytes.
__device__ __forceinline__ void store_activation(uint4* p, uint4 v) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile(
        "st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
        :
        : "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

__device__ __forceinline__ AFragments load_a(const uint4* sh, int i) {
    const unsigned addr = static_cast<unsigned>(
        __cvta_generic_to_shared(sh + i));
    uint4 left, right;
    // The right spatial half is eight uint4 records after the left.
    asm volatile(
        "{\n\t"
        ".reg .u32 a;\n\t"
        "mov.u32 a, %8;\n\t"
        "ld.shared.v4.u32 {%0,%1,%2,%3}, [a];\n\t"
        "ld.shared.v4.u32 {%4,%5,%6,%7}, [a+128];\n\t"
        "}"
        : "=r"(left.x), "=r"(left.y), "=r"(left.z), "=r"(left.w),
          "=r"(right.x), "=r"(right.y), "=r"(right.z), "=r"(right.w)
        : "r"(addr)
        : "memory");
    return {
        {left.x, right.x, left.y, right.y},
        {left.z, right.z, left.w, right.w}
    };
}

__device__ __forceinline__ void mma(
    float (&d)[4], const AFrag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float finish(float main, float corr, float b) {
    // Undo the residual scale, then the operand scales (16*128).
    return __fmaf_rn(__fmaf_rn(corr, 0x1p-11f, main), 0x1p-11f, b);
}

__device__ __forceinline__ void fold(
    Pick& p, Pick& q, const float (&main)[4], const float (&corr)[4],
    float b0, float b1, int c) {
    update(p, finish(main[0], corr[0], b0), c);
    update(p, finish(main[1], corr[1], b1), c + 1);
    update(q, finish(main[2], corr[2], b0), c);
    update(q, finish(main[3], corr[3], b1), c + 1);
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

__global__ void pack_half_filters(
    const float* __restrict__ w, uint4* __restrict__ packed,
    int* __restrict__ bad_tap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tap = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int ic = (lane & 3) * 2;
    bool bad = false;

    #pragma unroll
    for (int i = threadIdx.x; i < NTiles * 32; i += Threads) {
        const int oc = (i >> 5) * 8 + (lane >> 2);
        const float* f = w + (oc * 16 + ic) * 9 + tap;
        const HalfPair h0 = encode<128>(f[0], f[9], bad);
        const HalfPair h1 = encode<128>(f[72], f[81], bad);
        packed[tap * NTiles * 32 + i] =
            make_uint4(h0.hi, h1.hi, h0.lo, h1.lo);
    }

    const int any_bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) bad_tap[tap] = any_bad;
#endif
}

template<bool Save>
__global__ __launch_bounds__(Threads, 4) void half_compensated_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, const uint4* __restrict__ packed,
    const int* __restrict__ bad_tap, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winner, Geo g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 activations[Lines * Pitch];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q = lane >> 2;
    const int sub = lane & 3;
    const int n = blockIdx.z;
    const int by = TileY * blockIdx.y;
    const int bx = TileX * blockIdx.x;
    bool bad = false;
    if (warp == 0 && lane < Taps) bad = bad_tap[lane] != 0;

    // Each warp stages two channel pairs into a single record per x position.
    if (lane < TileX + 2) {
        const int ix = bx + lane;
        const int64_t plane = int64_t(g.ih) * g.iw;
        const int64_t cbase = (int64_t(n) * 16 + 2 * warp) * plane;
        #pragma unroll 1
        for (int r = 0; r < TileY + 2; ++r) {
            const int iy = by + r;
            float a0 = 0.0f, a1 = 0.0f, a8 = 0.0f, a9 = 0.0f;
            if (iy < g.ih && ix < g.iw) {
                const float* in = x + cbase + int64_t(iy) * g.iw + ix;
                a0 = in[0];
                a1 = in[plane];
                a8 = in[8 * plane];
                a9 = in[9 * plane];
            }
            const HalfPair h0 = encode<16>(a0, a1, bad);
            const HalfPair h1 = encode<16>(a8, a9, bad);
            const int i = (r * PairGroups + warp) * Pitch + lane;
            store_activation(activations + i,
                             make_uint4(h0.hi, h1.hi, h0.lo, h1.lo));
        }
    }

    // The block vote also publishes the shared activation tile.
    if (__syncthreads_or(bad)) {
        direct_tile<Save>(x, w, b, out, first, winner, g, n, by, bx);
        return;
    }

    const int oy0 = by + warp;
    const int oy1 = oy0 + Warps;
    if (oy0 >= g.oh) return;

    const int c0 = 2 * sub;
    Pick p0{CUDART_INF_F, c0}, q0 = p0, p1 = p0, q1 = p0;
    #pragma unroll 1
    for (int panel = 0; panel < NTiles; panel += Panel) {
        float m0[Panel][4] = {};
        float m1[Panel][4] = {};
        float e0[Panel][4] = {};
        float e1[Panel][4] = {};

        #pragma unroll 1
        for (int r = 0; r < 3; ++r) {
            // Pitch % 8 == 2: sub advances by two bank groups, and the
            // two q values in each eight-lane transaction fill adjacent groups.
            const int arow = ((warp + r) * PairGroups + sub) * Pitch + q;
            const uint4* brow = packed + ((r * 3 * NTiles + panel) * 32 + lane);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int i0 = arow + s;
                const int i1 = i0 + Warps * PairGroups * Pitch;
                const AFragments a0 = load_a(activations, i0);
                const AFragments a1 = load_a(activations, i1);

                #pragma unroll
                for (int j = 0; j < Panel; ++j) {
                    const uint4 f = __ldg(brow + (s * NTiles + j) * 32);
                    // Preserve the original FP32 accumulation order.
                    mma(m0[j], a0.hi, f.x, f.y);
                    mma(m1[j], a1.hi, f.x, f.y);
                    mma(e0[j], a0.hi, f.z, f.w);
                    mma(e1[j], a1.hi, f.z, f.w);
                    mma(e0[j], a0.lo, f.x, f.y);
                    mma(e1[j], a1.lo, f.x, f.y);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < Panel; ++j) {
            const int c = (panel + j) * 8 + c0;
            const float b0 = b[c];
            const float b1 = b[c + 1];
            fold(p0, q0, m0[j], e0[j], b0, b1, c);
            fold(p1, q1, m1[j], e1[j], b0, b1, c);
        }
    }

    p0 = reduce_min<4>(p0);
    q0 = reduce_min<4>(q0);
    p1 = reduce_min<4>(p1);
    q1 = reduce_min<4>(q1);

    if (sub == 0) {
        const int ox = bx + q;
        const int64_t i0 = (int64_t(n) * g.oh + oy0) * g.ow + ox;
        if (ox < g.ow) store<Save>(p0, i0, out, first, winner);
        if (ox + 8 < g.ow) store<Save>(q0, i0 + 8, out, first, winner);
        if (oy1 < g.oh) {
            const int64_t i1 = i0 + int64_t(Warps) * g.ow;
            if (ox < g.ow) store<Save>(p1, i1, out, first, winner);
            if (ox + 8 < g.ow) store<Save>(q1, i1 + 8, out, first, winner);
        }
    }
#endif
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

    if (tiled) {
        auto scratch = at::empty({4 * PackN + Taps}, x.options().dtype(at::kInt));
        int* raw = scratch.data_ptr<int>();
        auto* packed = reinterpret_cast<uint4*>(raw);
        int* bad_tap = raw + 4 * PackN;
        pack_half_filters<<<Taps, Threads, 0, stream>>>(wp, packed, bad_tap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid((g.ow + TileX - 1) / TileX,
                        (g.oh + TileY - 1) / TileY, g.n);
        half_compensated_conv<Save><<<grid, Threads, 0, stream>>>(
            xp, wp, bp, packed, bad_tap, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = int(std::min<int64_t>(
            (out.numel() - 1) / Warps + 1, 65535));
        direct_conv<Save><<<blocks, Threads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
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


# A100 SASS inspection, exact winner comparison, and latency measurement
# require a GPU run; these have not been performed here.
_ext = load_inline(
    name="conv_min_tanh_scaled_half_k16_panel4_shared_v4",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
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
