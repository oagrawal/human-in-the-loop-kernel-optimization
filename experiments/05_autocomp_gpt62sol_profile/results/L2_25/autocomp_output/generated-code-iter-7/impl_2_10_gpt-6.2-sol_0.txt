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
constexpr int kWarps = kThreads / 32;
constexpr int kTileX = 16;
constexpr int kTileY = 2 * kWarps;

constexpr int kStageX = kTileX + 2;
constexpr int kStageY = kTileY + 2;
constexpr int kChannelGroups = 4;
constexpr int kStagePairs = kStageY * kChannelGroups;
constexpr int kStageRowChunks = kStageX * kChannelGroups;
constexpr int kStageChunks = kStageY * kStageRowChunks;
constexpr int kStageRowBytes = kStageRowChunks * sizeof(uint4);
constexpr int kSecondRowBytes = kWarps * kStageRowBytes;

constexpr int kKTiles = 18;
constexpr int kNTiles = 8;
constexpr int kPanelTiles = 4;
constexpr int kPacked = kKTiles * kNTiles * 32;

static_assert(kNTiles == 2 * kPanelTiles, "two channel panels");
static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16,
              "ldmatrix rows must be 16-byte aligned");
static_assert(2 * kStageChunks * sizeof(uint4) == 23040,
              "high and residual buffers occupy 22.5 KiB");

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
        Pick q{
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
        const float* image =
            x + (int64_t(n) * g.ci + cbase + ic) * g.ih * g.iw;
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

// Retain the supplied direct FP32 path for other convolution geometries.
template <bool Save>
__global__ void general_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winners, Geometry g) {
    const int lane = threadIdx.x & 31;
    const int64_t plane = int64_t(g.oh) * g.ow;
    const int64_t sites = int64_t(g.n) * plane;

    for (int64_t i = int64_t(blockIdx.x) * kWarps + threadIdx.x / 32;
         i < sites; i += int64_t(gridDim.x) * kWarps) {
        const int n = i / plane;
        const int64_t s = i - int64_t(n) * plane;
        const int oy = s / g.ow;
        const int ox = s - int64_t(oy) * g.ow;
        Pick p{CUDART_INF_F, lane};

        for (int64_t oc = lane; oc < g.co; oc += 32) {
            const float v =
                __fadd_rn(conv_one(x, w, g, n, oy, ox, int(oc)), bias[oc]);
            p = update_pick(p, v, int(oc));
        }

        p = warp_min<32>(p);
        if (lane == 0) store_result<Save>(p, i, out, first, winners);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}

__device__ __forceinline__ unsigned residual(float x, unsigned hi) {
    return to_tf32(__fsub_rn(x, __uint_as_float(hi)));
}

#endif

// Same packed filter layout as the supplied implementation.
__global__ void pack_filters(
    const float* __restrict__ w, uint4* __restrict__ packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kPacked) return;

    const int lane = i & 31;
    const int j = (i >> 5) & 7;
    const int k = i >> 8;
    const int oc = j * 8 + (lane >> 2);
    const int ic = (k & 1) * 8 + (lane & 3);
    const int tap = k >> 1;

    const float v0 = w[(oc * 16 + ic) * 9 + tap];
    const float v1 = w[(oc * 16 + ic + 4) * 9 + tap];
    const unsigned h0 = to_tf32(v0);
    const unsigned h1 = to_tf32(v1);
    packed[i] = make_uint4(h0, h1, residual(v0, h0), residual(v1, h1));
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ int chunk_in_row(int local_x, int channel_group) {
    return local_x * kChannelGroups + (channel_group ^ ((local_x >> 1) & 3));
}

struct AFrag {
    unsigned v0, v1, v2, v3;
};

__device__ __forceinline__ AFrag load_a(unsigned shared_addr) {
    AFrag a;
    // A matrix row is one uint4. Each lane receives one adjacent b16
    // pair (one intact TF32 register) from each of the four matrices.
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a.v0), "=r"(a.v1), "=r"(a.v2), "=r"(a.v3)
        : "r"(shared_addr)
        : "memory");
    return a;
}

__device__ __forceinline__ void mma(
    float (&d)[4], const AFrag& a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(b0), "r"(b1));
}

// Splitting non-finite operands can change the result. Preserve the supplied
// per-site recomputation and its channel ordering.
__device__ __noinline__ Pick recompute_site(
    const float* x, const float* w, const float* bias,
    const Geometry& g, int n, int oy, int ox) {
    Pick p{CUDART_INF_F, 0};
    for (int oc = 0; oc < 64; ++oc) {
        const float v = __fadd_rn(conv_one(x, w, g, n, oy, ox, oc), bias[oc]);
        p = update_pick(p, v, oc);
    }
    return p;
}

__device__ __forceinline__ void update_row_picks(
    Pick& p, Pick& q, const float (&main)[4], const float (&corr)[4],
    float b0, float b1, int c) {
    p = update_pick(p, __fadd_rn(__fadd_rn(main[0], corr[0]), b0), c);
    p = update_pick(p, __fadd_rn(__fadd_rn(main[1], corr[1]), b1), c + 1);
    q = update_pick(q, __fadd_rn(__fadd_rn(main[2], corr[2]), b0), c);
    q = update_pick(q, __fadd_rn(__fadd_rn(main[3], corr[3]), b1), c + 1);
}

template <bool Save>
__device__ __forceinline__ void store_row(
    Pick p, Pick q, int n, int oy, int ox, const Geometry& g,
    const float* x, const float* w, const float* bias,
    float* out, float* first, int* winners) {
    const int64_t base = (int64_t(n) * g.oh + oy) * g.ow;
    if (ox < g.ow) {
        if (!isfinite(p.value)) p = recompute_site(x, w, bias, g, n, oy, ox);
        store_result<Save>(p, base + ox, out, first, winners);
    }
    if (ox + 8 < g.ow) {
        if (!isfinite(q.value)) q = recompute_site(x, w, bias, g, n, oy, ox + 8);
        store_result<Save>(q, base + ox + 8, out, first, winners);
    }
}

#endif

template <bool Save>
__global__ __launch_bounds__(kThreads, 4) void tensor_conv(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const uint4* __restrict__ packed,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sh_hi[kStageChunks];
    __shared__ uint4 sh_lo[kStageChunks];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int n = blockIdx.z;
    const int by = kTileY * blockIdx.y;
    const int bx = kTileX * blockIdx.x;

    // One warp stages a (local_y, channel_group) pair at a time.
    // Each of the four NCHW loads reads consecutive x positions across lanes.
    if (lane < kStageX) {
        const int ix = bx + lane;
        const int64_t plane = int64_t(g.ih) * g.iw;

        #pragma unroll 1
        for (int pair = warp; pair < kStagePairs; pair += kWarps) {
            const int local_y = pair >> 2;
            const int channel_group = pair & 3;
            const int iy = by + local_y;

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (iy < g.ih && ix < g.iw) {
                const float* p = x + (int64_t(n) * 16 + 4 * channel_group) * plane
                    + int64_t(iy) * g.iw + ix;
                v0 = p[0];
                v1 = p[plane];
                v2 = p[2 * plane];
                v3 = p[3 * plane];
            }

            const uint4 h = make_uint4(
                to_tf32(v0), to_tf32(v1), to_tf32(v2), to_tf32(v3));
            const uint4 l = make_uint4(
                residual(v0, h.x), residual(v1, h.y),
                residual(v2, h.z), residual(v3, h.w));
            const int chunk =
                local_y * kStageRowChunks + chunk_in_row(lane, channel_group);
            sh_hi[chunk] = h;
            sh_lo[chunk] = l;
        }
    }
    __syncthreads();

    const int oy0 = by + warp;
    const int oy1 = oy0 + kWarps;
    if (oy0 >= g.oh) return;  // Warp-uniform; all remaining loads use 32 lanes.

    const unsigned hi_base = static_cast<unsigned>(__cvta_generic_to_shared(sh_hi));
    const unsigned lo_base = static_cast<unsigned>(__cvta_generic_to_shared(sh_lo));
    const int lane_x = (lane & 7) + (lane & 8);
    const int lane_group = lane >> 4;

    const int c0 = sub * 2;
    Pick p0{CUDART_INF_F, c0};
    Pick q0{CUDART_INF_F, c0};
    Pick p1{CUDART_INF_F, c0};
    Pick q1{CUDART_INF_F, c0};

    #pragma unroll 1
    for (int panel = 0; panel < kNTiles; panel += kPanelTiles) {
        float main0[kPanelTiles][4] = {};
        float corr0[kPanelTiles][4] = {};
        float main1[kPanelTiles][4] = {};
        float corr1[kPanelTiles][4] = {};

        constexpr int kStepsPerFilterRow = 3 * 2;
        static_assert(kKTiles == 3 * kStepsPerFilterRow, "expected a 3x3 filter");

        #pragma unroll 1
        for (int r = 0; r < 3; ++r) {
            const unsigned row_bytes = (warp + r) * kStageRowBytes;
            const uint4* b_row =
                packed + ((r * kStepsPerFilterRow * kNTiles + panel) * 32 + lane);

            #pragma unroll 6
            for (int step = 0; step < kStepsPerFilterRow; ++step) {
                // Address-provider groups of eight lanes select, in order:
                // (x0, c0), (x0+8, c0), (x0, c0+4), (x0+8, c0+4).
                // The swizzle gives each group eight distinct bank quartets
                // even when the filter column shifts the x run by one or two.
                const int local_x = (step >> 1) + lane_x;
                const int channel_group = 2 * (step & 1) + lane_group;
                const unsigned a0 = row_bytes +
                    sizeof(uint4) * chunk_in_row(local_x, channel_group);
                const unsigned a1 = a0 + kSecondRowBytes;

                const AFrag h0 = load_a(hi_base + a0);
                const AFrag l0 = load_a(lo_base + a0);
                const AFrag h1 = load_a(hi_base + a1);
                const AFrag l1 = load_a(lo_base + a1);

                static_assert(kPanelTiles % 2 == 0, "paired channel-tile scheduling");

                #pragma unroll
                for (int j = 0; j < kPanelTiles; j += 2) {
                    const uint4 be = __ldg(b_row + (step * kNTiles + j) * 32);
                    const uint4 bo = __ldg(b_row + (step * kNTiles + j + 1) * 32);

                    // Start the correction chains for both rows and channel tiles.
                    mma(corr0[j],     h0, be.z, be.w);
                    mma(corr1[j],     h1, be.z, be.w);
                    mma(corr0[j + 1], h0, bo.z, bo.w);
                    mma(corr1[j + 1], h1, bo.z, bo.w);

                    // Issue independent work before consuming the correction results.
                    mma(main0[j],     h0, be.x, be.y);
                    mma(main1[j],     h1, be.x, be.y);
                    mma(main0[j + 1], h0, bo.x, bo.y);
                    mma(main1[j + 1], h1, bo.x, bo.y);

                    mma(corr0[j],     l0, be.x, be.y);
                    mma(corr1[j],     l1, be.x, be.y);
                    mma(corr0[j + 1], l0, bo.x, bo.y);
                    mma(corr1[j + 1], l1, bo.x, bo.y);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < kPanelTiles; ++j) {
            const int c = (panel + j) * 8 + c0;
            const float b0 = bias[c];
            const float b1 = bias[c + 1];
            update_row_picks(p0, q0, main0[j], corr0[j], b0, b1, c);
            update_row_picks(p1, q1, main1[j], corr1[j], b0, b1, c);
        }
    }

    p0 = warp_min<4>(p0);
    q0 = warp_min<4>(q0);
    p1 = warp_min<4>(p1);
    q1 = warp_min<4>(q1);

    const int ox = bx + quad;
    if (sub == 0) {
        store_row<Save>(p0, q0, n, oy0, ox, g, x, weight, bias, out, first, winners);
        if (oy1 < g.oh) {
            store_row<Save>(p1, q1, n, oy1, ox, g, x, weight, bias, out, first, winners);
        }
    }
#endif
}

template <bool Save>
void launch(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& out, at::Tensor& first, at::Tensor& winners, Geometry g,
    bool tiled, cudaStream_t stream) {
    const float* xp = x.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* fp = Save ? first.data_ptr<float>() : nullptr;
    int* ip = Save ? winners.data_ptr<int>() : nullptr;

    if (tiled) {
        auto storage = at::empty({kPacked, 4}, x.options().dtype(at::kInt));
        auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
        pack_filters<<<(kPacked + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            wp, packed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid(
            (g.ow + kTileX - 1) / kTileX,
            (g.oh + kTileY - 1) / kTileY,
            g.n);
        tensor_conv<Save><<<grid, kThreads, 0, stream>>>(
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

}  // namespace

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
        const bool tiled =
            g.ci == 16 && g.co == 64 && g.kh == 3 && g.kw == 3 &&
            g.groups == 1 && g.sy == 1 && g.sx == 1 &&
            g.py == 0 && g.px == 0 && g.dy == 1 && g.dx == 1 &&
            g.n <= 65535 && g.oh <= 65535 && g.ow <= imax - kTileX &&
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
    name="fused_a100_conv_min_tf32x3_ldmatrix_paired_ilp",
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
    # CONV_MIN_PTXAS_REPORT=1 python optimized.py --baseline original.py --profile-kernel
    # Use cuobjdump --dump-sass on the printed extension path to inspect the HMMA
    # schedule for tensor_conv<false>. Reference times: 4.47 ms kernel, 4.77 ms forward.
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", metavar="PATH")
    parser.add_argument("--profile-kernel", action="store_true")
    opts = parser.parse_args()

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    baseline = None
    if opts.baseline:
        spec = importlib.util.spec_from_file_location("original_conv_min", opts.baseline)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        baseline = original.ModelNew(16, 64, 3).cuda().eval()
        baseline.load_state_dict(model.state_dict())

    def assert_same_bits(actual, expected, label):
        if actual.dtype == torch.float32:
            nan = expected.isnan()
            assert torch.equal(actual.isnan(), nan), f"{label}: NaN mask differs"
            actual = actual.view(torch.int32)[~nan]
            expected = expected.view(torch.int32)[~nan]
        assert torch.equal(actual, expected), f"{label}: values differ"

    def check_both_modes(label, x, weight, bias, winner=None):
        c = model.conv
        args = (x, weight, bias, c.stride, c.padding, c.dilation, c.groups)
        for save in (False, True):
            got = _ext.fused_conv_min_forward(*args, save)
            ref = original._ext.fused_conv_min_forward(*args, save)
            for name, actual, expected in zip(("out", "first", "winners"), got, ref):
                assert_same_bits(actual, expected, f"{label}/{save}/{name}")
            if save and winner is not None:
                assert torch.all(got[2] == winner).item(), f"{label}: tie handling differs"

    def time_forward(module, x, iterations=30):
        for _ in range(8):
            module(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            module(x)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    def time_tensor_conv(module, x, iterations=10):
        from torch.profiler import ProfilerActivity, profile

        for _ in range(8):
            module(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(iterations):
                module(x)
            torch.cuda.synchronize()
        kernels = [
            event for event in prof.events()
            if event.device_type.name == "CUDA" and "tensor_conv" in event.name
        ]
        if len(kernels) != iterations:
            raise RuntimeError(f"Expected {iterations} tensor_conv launches, got {len(kernels)}")
        return sum(event.time_range.elapsed_us() for event in kernels) / (1000 * iterations)

    print(f"Extension: {_ext.__file__}")
    with torch.inference_mode():
        if baseline is not None:
            c = model.conv
            for h, w in ((6, 34), (7, 23), (10, 34), (11, 23), (3, 3)):
                sample = torch.rand(2, 16, h, w, device="cuda")
                check_both_modes(f"{h}x{w}", sample, c.weight, c.bias)

            sample = torch.rand(2, 16, 11, 23, device="cuda")
            tie_bias = torch.zeros_like(c.bias)
            tie_bias[[1, 34, 56]] = -0.25
            check_both_modes(
                "cross-panel ties", sample, torch.zeros_like(c.weight), tie_bias, winner=1
            )

            sample[0, 0, 0, 0] = float("nan")
            sample[0, 1, 2, 2] = float("inf")
            sample[1, 2, -1, -1] = -float("inf")
            check_both_modes("non-finite activations", sample, c.weight, c.bias)
            print("Both save modes match the baseline on tile edges, ties, and non-finite cases.")

        x = torch.rand(128, 16, 256, 256, device="cuda")
        if baseline is not None:
            assert_same_bits(model(x), baseline(x), "benchmark shape")

        new_ms = time_forward(model, x)
        print(f"Paired-MMA forward: {new_ms:.3f} ms")
        if baseline is not None:
            old_ms = time_forward(baseline, x)
            print(f"Baseline forward: {old_ms:.3f} ms; speedup: {old_ms / new_ms:.2f}x")

        if opts.profile_kernel:
            new_kernel_ms = time_tensor_conv(model, x)
            print(f"Paired-MMA tensor_conv<false>: {new_kernel_ms:.3f} ms")
            if baseline is not None:
                old_kernel_ms = time_tensor_conv(baseline, x)
                print(
                    f"Baseline tensor_conv<false>: {old_kernel_ms:.3f} ms; "
                    f"speedup: {old_kernel_ms / new_kernel_ms:.2f}x"
                )
