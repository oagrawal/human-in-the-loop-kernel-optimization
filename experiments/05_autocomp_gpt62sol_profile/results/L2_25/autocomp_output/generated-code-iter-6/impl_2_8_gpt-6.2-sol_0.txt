import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> conv_min_reuse_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups, bool save);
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
constexpr int TileX = 16;
constexpr int TileY = 4;
constexpr int Taps = 9;
constexpr int FilterTiles = 8;
constexpr int ShardTiles = FilterTiles / 2;
constexpr int PackThreads = FilterTiles * 32;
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
    return (!(value >= p.value) && !isnan(p.value))
        ? Pick{value, channel} : p;
}

__device__ __forceinline__ Pick merge(Pick a, Pick b) {
    const bool an = isnan(a.value);
    const bool bn = isnan(b.value);
    const bool take_b = (bn && !an) || b.value < a.value ||
        (((an && bn) || b.value == a.value) && b.channel < a.channel);
    return take_b ? b : a;
}

template <bool Save>
__device__ __forceinline__ void store(
    Pick p, int64_t idx, float* out, float* first, int* winners) {
    const float t = tanhf(p.value);
    out[idx] = tanhf(t);
    if constexpr (Save) {
        first[idx] = t;
        winners[idx] = p.channel;
    }
}

// Direct FP32 path for general geometry and non-encodable tiles.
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
    return !(fabsf(v) <= 1024.0f);
}

__device__ __forceinline__ uint2 encode_pair(float a, float b) {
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

__device__ __forceinline__ void scan_fragment(
    Pick& lo, Pick& hi, const float (&m)[4], const float (&r)[4],
    float b0, float b1, int c) {
    lo = scan(lo, combine(m[0], r[0], b0), c);
    lo = scan(lo, combine(m[1], r[1], b1), c + 1);
    hi = scan(hi, combine(m[2], r[2], b0), c);
    hi = scan(hi, combine(m[3], r[3], b1), c + 1);
}

__device__ __forceinline__ uint2 encode_pick(Pick p) {
    return make_uint2(__float_as_uint(p.value), unsigned(p.channel));
}

__device__ __forceinline__ Pick decode_pick(uint2 p) {
    return Pick{__uint_as_float(p.x), int(p.y)};
}

#endif

__global__ void pack_filters(
    const float* __restrict__ w, uint4* __restrict__ packed,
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
__global__ __launch_bounds__(Threads, 4) void halfpair_conv_reuse(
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint2 staged[Lines * Pitch];
    __shared__ uint2 upper[TileY][TileX];  // 512 bytes
    bool bad = false;

    if (lane < TileX + 2) {
        const int ix = bx + lane;
        const int64_t input_plane = int64_t(g.ih) * g.iw;
        for (int line = warp; line < Lines; line += TileY) {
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

    if (!tile_bad) {
        // Warps 0/2 handle rows 0/1, and warps 1/3 handle rows 2/3.
        // Warps 0/1 own channels 0..31, and warps 2/3 own channels 32..63.
        const int row0 = 2 * (warp & 1);
        const int shard = warp >> 1;
        const int jbase = ShardTiles * shard;
        const int quad = lane >> 2;
        const int sub = lane & 3;
        const int a_base = (row0 * 8 + sub) * Pitch + quad;
        const uint4* filter = packed + jbase * 32 + lane;

        float m0[ShardTiles][4] = {};
        float r0[ShardTiles][4] = {};
        float m1[ShardTiles][4] = {};
        float r1[ShardTiles][4] = {};

        #pragma unroll 1
        for (int tap = 0; tap < Taps; ++tap) {
            const int r = tap / 3;
            const int s = tap - 3 * r;
            const int a = a_base + r * (8 * Pitch) + s;
            const int b = a + 8 * Pitch;

            const uint2 a0 = staged[a];
            const uint2 a1 = staged[a + 8];
            const uint2 a2 = staged[a + 4 * Pitch];
            const uint2 a3 = staged[a + 4 * Pitch + 8];
            const uint2 b0 = staged[b];
            const uint2 b1 = staged[b + 8];
            const uint2 b2 = staged[b + 4 * Pitch];
            const uint2 b3 = staged[b + 4 * Pitch + 8];

            #pragma unroll
            for (int j = 0; j < ShardTiles; ++j) {
                const uint4 f = __ldg(filter + j * 32);

                // Reuse this B fragment for both rows. Each accumulator
                // still sees the same tap and cross-product order.
                mma16(m0[j], a0.x, a1.x, a2.x, a3.x, f.x, f.y);
                mma16(m1[j], b0.x, b1.x, b2.x, b3.x, f.x, f.y);
                mma16(r0[j], a0.x, a1.x, a2.x, a3.x, f.z, f.w);
                mma16(r1[j], b0.x, b1.x, b2.x, b3.x, f.z, f.w);
                mma16(r0[j], a0.y, a1.y, a2.y, a3.y, f.x, f.y);
                mma16(r1[j], b0.y, b1.y, b2.y, b3.y, f.x, f.y);
            }
            filter += PackThreads;
        }

        const int cbase = 8 * jbase + 2 * sub;
        Pick lo[2] = {{CUDART_INF_F, cbase}, {CUDART_INF_F, cbase}};
        Pick hi[2] = {{CUDART_INF_F, cbase}, {CUDART_INF_F, cbase}};

        #pragma unroll
        for (int j = 0; j < ShardTiles; ++j) {
            const int c = cbase + 8 * j;
            const float b0 = bias[c];
            const float b1 = bias[c + 1];
            scan_fragment(lo[0], hi[0], m0[j], r0[j], b0, b1, c);
            scan_fragment(lo[1], hi[1], m1[j], r1[j], b0, b1, c);
        }

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            lo[k] = min4(lo[k]);
            hi[k] = min4(hi[k]);
        }

        if (shard == 1 && sub == 0) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                upper[row0 + k][quad] = encode_pick(lo[k]);
                upper[row0 + k][quad + 8] = encode_pick(hi[k]);
            }
        }

        // Partial output tiles also participate in the block-wide merge.
        __syncthreads();

        if (shard == 0 && sub == 0) {
            const int ox = bx + quad;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int oy = by + row0 + k;
                if (oy < g.oh) {
                    const int64_t base = (int64_t(n) * g.oh + oy) * g.ow;
                    if (ox < g.ow) {
                        const Pick p = decode_pick(upper[row0 + k][quad]);
                        store<Save>(merge(lo[k], p), base + ox,
                                    out, first, winners);
                    }
                    if (ox + 8 < g.ow) {
                        const Pick p = decode_pick(upper[row0 + k][quad + 8]);
                        store<Save>(merge(hi[k], p), base + ox + 8,
                                    out, first, winners);
                    }
                }
            }
        }
        return;
    }
#endif

    const int oy = by + warp;
    const int ox = bx + lane;
    if (oy < g.oh && lane < TileX && ox < g.ow) {
        const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
        store<Save>(spatial_site_fp32(x, w, bias, g, n, oy, ox),
                    i, out, first, winners);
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
        // Repack on the current stream so in-place weight updates are visible.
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
        halfpair_conv_reuse<Save><<<grid, Threads, 0, stream>>>(
            xp, wp, bp, packed, bad_tap, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        const int blocks = static_cast<int>(
            std::min<int64_t>((out.numel() - 1) / Threads + 1, 65535));
        spatial_conv_fp32<Save><<<blocks, Threads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

std::vector<at::Tensor> conv_min_reuse_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
    const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation,
    int64_t groups, bool save) {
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


_ext = load_inline(
    name="a100_conv_min_tanh_phase6_reuse_m32n32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_reuse_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winners = _ext.conv_min_reuse_forward(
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
        return _ext.conv_min_reuse_forward(*args, False)[0]
