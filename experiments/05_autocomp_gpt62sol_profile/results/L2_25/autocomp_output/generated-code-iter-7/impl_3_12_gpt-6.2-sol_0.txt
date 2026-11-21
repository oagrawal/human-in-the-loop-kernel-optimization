import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> conv_min_halfpair_forward(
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
#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int SpatialThreads = 128;
constexpr int HalfpairThreads = 64;
constexpr int HalfpairWarps = HalfpairThreads / 32;
constexpr int RowsPerWarp = 2;
constexpr int TileX = 16;
constexpr int TileY = HalfpairWarps * RowsPerWarp;
constexpr int Taps = 9;
constexpr int NTiles = 8;
constexpr int GroupTiles = 4;
constexpr int PackThreads = NTiles * 32;
constexpr int PackedCount = Taps * PackThreads;
constexpr int Lines = (TileY + 2) * 8;
constexpr int Pitch = 20;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick scan(Pick p, float value, int channel) {
    // Channels are visited in ascending order. Keep the first tie or NaN.
    return (!(value >= p.value) && !isnan(p.value))
        ? Pick{value, channel} : p;
}

__device__ __forceinline__ Pick merge(Pick a, Pick b) {
    const bool an = isnan(a.value);
    const bool bn = isnan(b.value);
    const bool take_b = (bn && !an) || (b.value < a.value) ||
        (((an && bn) || b.value == a.value) && b.channel < a.channel);
    return take_b ? b : a;
}

template <bool Save>
__device__ __forceinline__ void store(
    Pick p, int64_t i, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winners[i] = p.channel;
    }
}

__device__ __noinline__ Pick spatial_site_fp32(
    const float* x, const float* w, const float* bias, const Geometry& g,
    int n, int oy, int ox) {
    const int cin = g.ci / g.groups;
    const int cout = g.co / g.groups;
    const int64_t y0 = int64_t(oy) * g.sy - g.py;
    const int64_t x0 = int64_t(ox) * g.sx - g.px;
    const int64_t ip = int64_t(g.ih) * g.iw;
    const int64_t kp = int64_t(g.kh) * g.kw;
    Pick p{CUDART_INF_F, 0};

    for (int oc = 0; oc < g.co; ++oc) {
        const int cbase = (oc / cout) * cin;
        const float* img = x + (int64_t(n) * g.ci + cbase) * ip;
        const float* ker = w + int64_t(oc) * cin * kp;
        float sum = 0.0f;

        for (int ic = 0; ic < cin; ++ic) {
            for (int r = 0; r < g.kh; ++r) {
                const int64_t iy = y0 + int64_t(r) * g.dy;
                if (iy < 0 || iy >= g.ih) continue;
                const float* row = img + iy * g.iw;
                for (int s = 0; s < g.kw; ++s) {
                    const int64_t ix = x0 + int64_t(s) * g.dx;
                    if (ix >= 0 && ix < g.iw) {
                        sum = __fmaf_rn(row[ix], ker[int64_t(r) * g.kw + s], sum);
                    }
                }
            }
            img += ip;
            ker += kp;
        }
        p = scan(p, __fadd_rn(sum, bias[oc]), oc);
        if (isnan(p.value)) break;
    }
    return p;
}

template <bool Save>
__global__ void spatial_conv_fp32(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t sites = int64_t(g.n) * plane;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < sites; i += int64_t(gridDim.x) * blockDim.x) {
        const int n = i / plane;
        const int64_t site = i - int64_t(n) * plane;
        const int oy = site / g.ow;
        const int ox = site - int64_t(oy) * g.ow;
        store<Save>(spatial_site_fp32(x, w, bias, g, n, oy, ox),
                    i, out, first, winners);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned half2_bits(__half2 v) {
    const __half2_raw raw = v;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ bool outside_range(float v) {
    // The negated comparison also catches NaNs and infinities.
    return !(fabsf(v) <= 1024.0f);
}

__device__ __forceinline__ uint2 encode_pair(float a, float b) {
    // v ~= 2^-5 * (hi + 2^-11 * lo).
    const float sa = a * 0x1p5f;
    const float sb = b * 0x1p5f;
    const __half2 hi = __floats2half2_rn(sa, sb);
    const float2 h = __half22float2(hi);
    const __half2 lo = __floats2half2_rn(
        __fsub_rn(sa, h.x) * 0x1p11f,
        __fsub_rn(sb, h.y) * 0x1p11f);
    return make_uint2(half2_bits(hi), half2_bits(lo));
}

__device__ __forceinline__ void mma16(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct AFragment {
    uint2 a0, a1, a2, a3;
};

__device__ __forceinline__ AFragment load_activation(
    const uint2* staged, int a) {
    return {staged[a], staged[a + 8],
            staged[a + 4 * Pitch], staged[a + 4 * Pitch + 8]};
}

__device__ __forceinline__ uint4 load_filter(const uint4* addr) {
    // Issue one vector read at PTX level; both rows consume its registers.
    uint4 f;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w)
        : "l"(addr)
        : "memory");
    return f;
}

__device__ __forceinline__ void update_row(
    float (&main)[4], float (&corr)[4], const AFragment& a, const uint4& f) {
    mma16(main, a.a0.x, a.a1.x, a.a2.x, a.a3.x, f.x, f.y);
    mma16(corr, a.a0.x, a.a1.x, a.a2.x, a.a3.x, f.z, f.w);
    mma16(corr, a.a0.y, a.a1.y, a.a2.y, a.a3.y, f.x, f.y);
}

__device__ __forceinline__ Pick min4(Pick p) {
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

__device__ __forceinline__ float combine(float main, float corr, float bias) {
    return __fadd_rn(__fmaf_rn(corr, 0x1p-21f, main * 0x1p-10f), bias);
}

#endif

__global__ void pack_filters(
    const float* __restrict__ w,
    uint4* __restrict__ packed,
    int* __restrict__ bad_tap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int j = t >> 5;
    const int tap = blockIdx.x;
    const int oc = 8 * j + (lane >> 2);
    const int ic = 2 * (lane & 3);
    const float* f = w + (oc * 16 + ic) * Taps + tap;
    const float a = f[0];
    const float b = f[Taps];
    const float c = f[8 * Taps];
    const float d = f[9 * Taps];
    const uint2 p = encode_pair(a, b);
    const uint2 q = encode_pair(c, d);
    packed[tap * PackThreads + t] = make_uint4(p.x, q.x, p.y, q.y);

    const int bad = __syncthreads_or(
        outside_range(a) || outside_range(b) ||
        outside_range(c) || outside_range(d));
    if (t == 0) bad_tap[tap] = bad;
#endif
}

template <bool Save>
__global__ __launch_bounds__(HalfpairThreads, 8) void halfpair_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, const uint4* __restrict__ packed,
    const int* __restrict__ bad_tap, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.z;
    const int by = TileY * blockIdx.y;
    const int bx = TileX * blockIdx.x;
    const int row0 = RowsPerWarp * warp;
    const int oy0 = by + row0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint2 staged[Lines * Pitch];
    bool bad = false;

    // The two warps stage alternating lines of the same six-row tile.
    if (lane < TileX + 2) {
        const int ix = bx + lane;
        const int64_t input_plane = int64_t(g.ih) * g.iw;
        for (int line = warp; line < Lines; line += HalfpairWarps) {
            const int iy = by + (line >> 3);
            const int ic = 2 * (line & 7);
            float a = 0.0f;
            float b = 0.0f;
            if (iy < g.ih && ix < g.iw) {
                const int64_t idx = (int64_t(n) * 16 + ic) * input_plane
                                  + int64_t(iy) * g.iw + ix;
                a = x[idx];
                b = x[idx + input_plane];
            }
            bad |= outside_range(a) || outside_range(b);
            staged[line * Pitch + lane] = encode_pair(a, b);
        }
    }
    if (warp == 0 && lane < Taps) bad |= bad_tap[lane] != 0;

    const int tile_bad = __syncthreads_or(bad);
    // A warp may leave only after it publishes its shared-memory lines.
    if (oy0 >= g.oh) return;

    if (!tile_bad) {
        const int quad = lane >> 2;
        const int sub = lane & 3;
        const Pick initial{CUDART_INF_F, 2 * sub};
        Pick p[RowsPerWarp] = {initial, initial};
        Pick q[RowsPerWarp] = {initial, initial};

        #pragma unroll 1
        for (int group_base = 0; group_base < NTiles; group_base += GroupTiles) {
            float main[RowsPerWarp][GroupTiles][4] = {};
            float corr[RowsPerWarp][GroupTiles][4] = {};
            const uint4* group_weights = packed + group_base * 32 + lane;

            #pragma unroll 1
            for (int tap = 0; tap < Taps; ++tap) {
                const int r = tap / 3;
                const int s = tap - r * 3;
                const int a = ((row0 + r) * 8 + sub) * Pitch + quad + s;
                const AFragment upper = load_activation(staged, a);
                const AFragment lower = load_activation(staged, a + 8 * Pitch);
                const uint4* tap_weights = group_weights + tap * PackThreads;

                #pragma unroll
                for (int j = 0; j < GroupTiles; ++j) {
                    const uint4 f = load_filter(tap_weights + j * 32);
                    update_row(main[0][j], corr[0][j], upper, f);
                    update_row(main[1][j], corr[1][j], lower, f);
                }
            }

            #pragma unroll
            for (int j = 0; j < GroupTiles; ++j) {
                const int c = 8 * (group_base + j) + 2 * sub;
                const float b0 = bias[c];
                const float b1 = bias[c + 1];

                #pragma unroll
                for (int row = 0; row < RowsPerWarp; ++row) {
                    p[row] = scan(p[row],
                        combine(main[row][j][0], corr[row][j][0], b0), c);
                    p[row] = scan(p[row],
                        combine(main[row][j][1], corr[row][j][1], b1), c + 1);
                    q[row] = scan(q[row],
                        combine(main[row][j][2], corr[row][j][2], b0), c);
                    q[row] = scan(q[row],
                        combine(main[row][j][3], corr[row][j][3], b1), c + 1);
                }
            }
        }

        #pragma unroll
        for (int row = 0; row < RowsPerWarp; ++row) {
            p[row] = min4(p[row]);
            q[row] = min4(q[row]);
        }

        if (sub == 0) {
            const int ox = bx + quad;
            #pragma unroll
            for (int row = 0; row < RowsPerWarp; ++row) {
                const int oy = oy0 + row;
                if (oy < g.oh) {
                    const int64_t base = (int64_t(n) * g.oh + oy) * g.ow;
                    if (ox < g.ow) store<Save>(p[row], base + ox, out, first, winners);
                    if (ox + 8 < g.ow) {
                        store<Save>(q[row], base + ox + 8, out, first, winners);
                    }
                }
            }
        }
        return;
    }
#endif

    // Preserve the original range-guarded FP32 accumulation for this tile.
    const int ox = bx + lane;
    if (lane < TileX && ox < g.ow) {
        #pragma unroll
        for (int row = 0; row < RowsPerWarp; ++row) {
            const int oy = oy0 + row;
            if (oy < g.oh) {
                const int64_t base = (int64_t(n) * g.oh + oy) * g.ow;
                store<Save>(spatial_site_fp32(x, w, bias, g, n, oy, ox),
                            base + ox, out, first, winners);
            }
        }
    }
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
        // Repack on the current stream so weight updates remain visible.
        auto storage = at::empty(
            {4 * PackedCount + Taps}, x.options().dtype(at::kInt));
        int* raw = storage.data_ptr<int>();
        auto* packed = reinterpret_cast<uint4*>(raw);
        auto* bad_tap = raw + 4 * PackedCount;
        pack_filters<<<Taps, PackThreads, 0, stream>>>(wp, packed, bad_tap);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid(
            (g.ow + TileX - 1) / TileX,
            (g.oh + TileY - 1) / TileY,
            g.n);
        halfpair_conv<Save><<<grid, HalfpairThreads, 0, stream>>>(
            xp, wp, bp, packed, bad_tap, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>(
            std::min<int64_t>((out.numel() - 1) / SpatialThreads + 1, 65535));
        spatial_conv_fp32<Save><<<blocks, SpatialThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

std::vector<at::Tensor> conv_min_halfpair_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups,
    bool save) {
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() &&
                bias.device() == x.device(),
                "expected input, weight, and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && w.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "expected two spatial parameters per argument");
    for (int i = 0; i < 2; ++i) {
        TORCH_CHECK(stride[i] > 0 && stride[i] <= INT_MAX &&
                    padding[i] >= 0 && padding[i] <= INT_MAX &&
                    dilation[i] > 0 && dilation[i] <= INT_MAX,
                    "invalid convolution parameters");
    }
    for (auto d : x.sizes()) TORCH_CHECK(d <= INT_MAX, "input dimension too large");
    for (auto d : w.sizes()) TORCH_CHECK(d <= INT_MAX, "weight dimension too large");
    TORCH_CHECK(groups > 0 && groups <= INT_MAX && x.size(1) > 0 &&
                w.size(0) > 0 && x.size(1) == w.size(1) * groups &&
                w.size(0) % groups == 0 && bias.size(0) == w.size(0),
                "invalid convolution channels");
    TORCH_CHECK(x.size(2) > 0 && x.size(3) > 0 &&
                w.size(2) > 0 && w.size(3) > 0, "empty spatial dimension");

    const int64_t nh =
        x.size(2) + 2 * padding[0] - dilation[0] * (w.size(2) - 1) - 1;
    const int64_t nw =
        x.size(3) + 2 * padding[1] - dilation[1] * (w.size(3) - 1) - 1;
    TORCH_CHECK(nh >= 0 && nw >= 0, "kernel exceeds padded input");
    const int64_t oh = nh / stride[0] + 1;
    const int64_t ow = nw / stride[1] + 1;
    TORCH_CHECK(oh <= INT_MAX && ow <= INT_MAX, "output dimension too large");

    const Geometry g{
        int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3)),
        int(w.size(0)), int(w.size(2)), int(w.size(3)), int(oh), int(ow),
        int(stride[0]), int(stride[1]), int(padding[0]), int(padding[1]),
        int(dilation[0]), int(dilation[1]), int(groups)
    };

    const c10::cuda::CUDAGuard guard(x.device());
    const std::vector<int64_t> shape{x.size(0), 1, oh, ow};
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
            g.n <= 65535 && (oh + TileY - 1) / TileY <= 65535 &&
            ow <= INT_MAX - 32 &&
            at::cuda::getCurrentDeviceProperties()->major >= 8;
        const auto xc = x.contiguous();
        const auto wc = w.contiguous();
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


# A100 spill counts, SASS, correctness, and latency have not been measured here.
# For spill diagnostics, rebuild with "-Xptxas=-v" and verbose=True.
_ext = load_inline(
    name="a100_conv_min_tanh_halfpair_k16_group4_rowpair",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_halfpair_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winners = _ext.conv_min_halfpair_forward(
            x, weight, bias, stride, padding, dilation, groups, True
        )
        ctx.save_for_backward(x, weight, out, first, winners)
        ctx.geometry = stride, padding, dilation, groups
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
        return _ext.conv_min_halfpair_forward(*args, False)[0]
