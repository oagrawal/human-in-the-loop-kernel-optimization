import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> winograd_forward(
    const at::Tensor& x, const at::Tensor& w,
    const at::Tensor& bias, bool save);

at::Tensor winograd_grad_conv(
    const at::Tensor& grad, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winner);
"""


_CUDA = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int CI = 16;
constexpr int CO = 64;
constexpr int TX = 16;
constexpr int TY = 4;
constexpr int Sites = TX * TY;
constexpr int Warps = 8;
constexpr int Threads = 32 * Warps;
constexpr int RW = TX + 2;
constexpr int RH = TY + 2;
constexpr int RawPitch = 24;
constexpr int Tiles = Sites / 4;
constexpr int AStride = Tiles * (CI / 2);
constexpr int BStride = 32 * Warps;
constexpr int FilterCount = 16 * BStride;
constexpr unsigned Full = 0xffffffffu;

struct Pick {
    float value;
    int channel;
};

template <bool Save>
struct MinScratch {
    float value[Warps][Sites];
    int channel[Save ? Warps * Sites : 1];
};

template <bool Save>
union Work {
    float raw[CI * RH * RawPitch];
    MinScratch<Save> mins;
};

__device__ __forceinline__ bool unsafe(float v) {
    // This also rejects NaNs and infinities. The largest possible
    // activation transform is 4*256, safely representable after scaling.
    return !(fabsf(v) <= 256.0f);
}

template <bool Save>
__device__ __forceinline__ Pick min_left(Pick a, Pick b) {
    if constexpr (Save) {
        // Every reduction combines consecutive channel intervals in
        // ascending order, so the left operand wins ties and paired NaNs.
        return (!(b.value >= a.value) && !isnan(a.value)) ? b : a;
    } else {
        float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("min.NaN.f32 %0, %1, %2;"
            : "=f"(v) : "f"(a.value), "f"(b.value));
#else
        v = isnan(a.value) ? a.value
                           : (isnan(b.value) ? b.value : fminf(a.value, b.value));
#endif
        return {v, 0};
    }
}

template <bool Save>
__device__ __forceinline__ Pick down(Pick p, int delta, int width) {
    Pick q{__shfl_down_sync(Full, p.value, delta, width), 0};
    if constexpr (Save)
        q.channel = __shfl_down_sync(Full, p.channel, delta, width);
    return q;
}

template <bool Save>
__device__ __forceinline__ void write_result(
    Pick p, int64_t i, float* out, float* first, int* winner) {
    const float t = tanhf(p.value);
    out[i] = tanhf(t);
    if constexpr (Save) {
        first[i] = t;
        winner[i] = p.channel;
    }
}

// One scalar occupies two halves: high followed by scaled residual.
__device__ __forceinline__ unsigned split_half(float v) {
    const float s = v * 0x1p5f;
    const __half hi = __float2half_rn(s);
    const __half lo = __float2half_rn(
        __fsub_rn(s, __half2float(hi)) * 0x1p11f);
    return unsigned(__half_as_ushort(hi))
         | (unsigned(__half_as_ushort(lo)) << 16);
}

// Form separate half2 registers for the high and residual components.
__device__ __forceinline__ uint2 make_pair(unsigned a, unsigned b) {
    return make_uint2((a & 0xffffu) | (b << 16),
                      (a >> 16) | (b & 0xffff0000u));
}

__device__ __forceinline__ float filter_axis(
    int r, float a, float b, float c) {
    if (r == 0) return a;
    if (r == 3) return c;
    return ((r == 1 ? a + b : a - b) + c) * 0.5f;
}

// A warp produces one vertical coefficient for eight output channels,
// in the B-fragment layout consumed by m16n8k16.
__global__ void pack_filters(
    const float* __restrict__ w, uint4* __restrict__ packed,
    int* __restrict__ bad_group) {
    const int g = blockIdx.x & 7;
    const int r = blockIdx.x >> 3;
    const int lane = threadIdx.x;
    const int oc = 8 * g + (lane >> 2);
    const int ic = 2 * (lane & 3);
    float v[4][3];
    bool bad = false;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = ic + (k & 1) + (k >= 2 ? 8 : 0);
        const float* f = w + (oc * CI + c) * 9;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float a = f[j];
            const float b = f[j + 3];
            const float c0 = f[j + 6];
            bad |= unsafe(a) || unsafe(b) || unsafe(c0);
            v[k][j] = filter_axis(r, a, b, c0);
        }
    }

    if (r == 0) {
        const int any_bad = __any_sync(Full, bad);
        if (lane == 0) bad_group[g] = any_bad;
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        unsigned u[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            u[k] = split_half(filter_axis(s, v[k][0], v[k][1], v[k][2]));

        const uint2 p = make_pair(u[0], u[1]);
        const uint2 q = make_pair(u[2], u[3]);
        packed[(4 * r + s) * BStride + 32 * g + lane] =
            make_uint4(p.x, q.x, p.y, q.y);
    }
}

__device__ __forceinline__ void transform_input(
    const float* raw, uint2* staged, int tid) {
    const int tile = tid & (Tiles - 1);
    const int ic = tid >> 4;
    const int y = 2 * (tile >> 3);
    const int x = 2 * (tile & 7);
    const int parity = ic & 1;
    const float* p = raw + (ic * RH + y) * RawPitch + x;
    float h[4][4];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* row = p + r * RawPitch;
        const float a = row[0 ^ parity];
        const float b = row[1 ^ parity];
        const float c = row[2 ^ parity];
        const float d = row[3 ^ parity];
        h[r][0] = a - c;
        h[r][1] = b + c;
        h[r][2] = c - b;
        h[r][3] = b - d;
    }

    // Swizzle the K-pair index by the high tile bits. A half warp can
    // write 16 tile transforms without bank conflicts, and the same
    // layout supports conflict-free 8-byte A-fragment loads.
    const int slot = (ic >> 3) * 64 + 4 * tile
                   + (((ic >> 1) & 3) ^ (tile >> 2));
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float z[4] = {
            h[0][s] - h[2][s],
            h[1][s] + h[2][s],
            h[2][s] - h[1][s],
            h[1][s] - h[3][s],
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const unsigned a = split_half(z[r]);
            const unsigned b = __shfl_xor_sync(Full, a, 16);
            if (parity == 0)
                staged[(4 * r + s) * AStride + slot] = make_pair(a, b);
        }
    }
}

__device__ __forceinline__ void mma(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <int Coeff>
__device__ __forceinline__ void product(
    float (&m)[4], const uint2* a, int slot, const uint4* b) {
    a += Coeff * AStride;
    const uint2 a0 = a[slot];
    const uint2 a1 = a[slot ^ 34];  // tile + 8
    const uint2 a2 = a[slot ^ 64];  // K + 8
    const uint2 a3 = a[slot ^ 98];  // tile + 8, K + 8
    const uint4 f = __ldg(b + Coeff * BStride);
    float hi[4] = {};
    float lo[4] = {};
    mma(hi, a0.x, a1.x, a2.x, a3.x, f.x, f.y);
    mma(lo, a0.x, a1.x, a2.x, a3.x, f.z, f.w);
    mma(lo, a0.y, a1.y, a2.y, a3.y, f.x, f.y);

    // Preserve the common 2^10 scale through the inverse transform.
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        m[i] = __fmaf_rn(lo[i], 0x1p-11f, hi[i]);
}

template <int Row>
__device__ __forceinline__ void inverse_row(
    float (&left)[4], float (&right)[4],
    const uint2* a, int slot, const uint4* b) {
    float tmp[4];
    product<4 * Row>(left, a, slot, b);
    product<4 * Row + 1>(right, a, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        left[i] += right[i];

    product<4 * Row + 2>(tmp, a, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        left[i] += tmp[i];
        right[i] -= tmp[i];
    }

    product<4 * Row + 3>(tmp, a, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        right[i] -= tmp[i];
}

template <bool Save, int DY, int DX>
__device__ __forceinline__ void reduce_fragment(
    const float (&f)[4], float b0, float b1, int warp, int lane,
    MinScratch<Save>& s) {
    const int sub = lane & 3;
    const int oc = 8 * warp + 2 * sub;
    Pick p = min_left<Save>(
        {__fmaf_rn(f[0], 0x1p-10f, b0), oc},
        {__fmaf_rn(f[1], 0x1p-10f, b1), oc + 1});
    Pick q = min_left<Save>(
        {__fmaf_rn(f[2], 0x1p-10f, b0), oc},
        {__fmaf_rn(f[3], 0x1p-10f, b1), oc + 1});

    p = min_left<Save>(p, down<Save>(p, 1, 4));
    q = min_left<Save>(q, down<Save>(q, 1, 4));
    p = min_left<Save>(p, down<Save>(p, 2, 4));
    q = min_left<Save>(q, down<Save>(q, 2, 4));

    if (sub == 0) {
        const int j = DY * TX + 2 * (lane >> 2) + DX;
        s.value[warp][j] = p.value;
        s.value[warp][j + 2 * TX] = q.value;
        if constexpr (Save) {
            s.channel[warp * Sites + j] = p.channel;
            s.channel[warp * Sites + j + 2 * TX] = q.channel;
        }
    }
}

// A nonfinite value must not spread to adjacent receptive fields via
// the transform. For exceptional tiles, evaluate each site independently
// in FP32, using a warp for the output channels and reusing the input tile.
template <bool Save>
__device__ __noinline__ void direct_tile(
    const float* raw, const float* w, const float* bias,
    float* out, float* first, int* winner,
    int n, int bx, int by, int oh, int ow, int warp, int lane) {
    const int oc = 2 * lane;
    const float* wa = w + oc * CI * 9;
    const float* wb = wa + CI * 9;
    for (int j = warp; j < Sites; j += Warps) {
        const int y = j / TX;
        const int x = j % TX;
        if (by + y >= oh || bx + x >= ow)
            continue;

        float a = 0.0f, b = 0.0f;
        #pragma unroll 1
        for (int c = 0; c < CI; ++c) {
            const float* d = raw + (c * RH + y) * RawPitch;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float v = d[r * RawPitch + ((x + s) ^ (c & 1))];
                    a = __fmaf_rn(v, wa[c * 9 + r * 3 + s], a);
                    b = __fmaf_rn(v, wb[c * 9 + r * 3 + s], b);
                }
            }
        }
        Pick p = min_left<Save>({__fadd_rn(a, bias[oc]), oc},
                                {__fadd_rn(b, bias[oc + 1]), oc + 1});
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
            p = min_left<Save>(p, down<Save>(p, d, 32));

        if (lane == 0) {
            const int64_t i = (int64_t(n) * oh + by + y) * ow + bx + x;
            write_result<Save>(p, i, out, first, winner);
        }
    }
}

template <bool Save>
__global__ __launch_bounds__(Threads, 4) void winograd_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ bias, const uint4* __restrict__ packed,
    const int* __restrict__ bad_group, float* __restrict__ out,
    float* __restrict__ first, int* __restrict__ winner, int ih, int iw) {
    __shared__ Work<Save> work;
    __shared__ uint2 staged[16 * AStride];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.z;
    const int by = blockIdx.y * TY;
    const int bx = blockIdx.x * TX;
    const int oh = ih - 2;
    const int ow = iw - 2;
    const int64_t ip = int64_t(ih) * iw;
    const float* batch = x + int64_t(n) * CI * ip;
    bool bad = tid < Warps && bad_group[tid] != 0;

    #pragma unroll 1
    for (int j = tid; j < CI * RH * RW; j += Threads) {
        const int c = j / (RH * RW);
        const int rem = j % (RH * RW);
        const int ry = rem / RW;
        const int rx = rem % RW;
        const int y = by + ry;
        const int col = bx + rx;
        float v = 0.0f;
        if (y < ih && col < iw)
            v = batch[int64_t(c) * ip + int64_t(y) * iw + col];

        // The row pitch and parity swizzle distribute both channel halves
        // of a transforming warp across distinct shared-memory banks.
        work.raw[(c * RH + ry) * RawPitch + (rx ^ (c & 1))] = v;
        bad |= unsafe(v);
    }

    if (__syncthreads_or(bad)) {
        direct_tile<Save>(work.raw, w, bias, out, first, winner,
                          n, bx, by, oh, ow, warp, lane);
        return;
    }

    transform_input(work.raw, staged, tid);
    __syncthreads();  // Publish A, and release work.raw for reuse.

    const int slot = lane ^ (lane >> 4);
    const uint4* b = packed + tid;
    float top_l[4], top_r[4], bot_l[4], bot_r[4], tmp_l[4], tmp_r[4];

    inverse_row<0>(top_l, top_r, staged, slot, b);
    inverse_row<1>(bot_l, bot_r, staged, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        top_l[i] += bot_l[i];
        top_r[i] += bot_r[i];
    }

    inverse_row<2>(tmp_l, tmp_r, staged, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        top_l[i] += tmp_l[i];
        top_r[i] += tmp_r[i];
        bot_l[i] -= tmp_l[i];
        bot_r[i] -= tmp_r[i];
    }

    const int oc = 8 * warp + 2 * (lane & 3);
    const float b0 = bias[oc];
    const float b1 = bias[oc + 1];
    reduce_fragment<Save, 0, 0>(top_l, b0, b1, warp, lane, work.mins);
    reduce_fragment<Save, 0, 1>(top_r, b0, b1, warp, lane, work.mins);

    inverse_row<3>(tmp_l, tmp_r, staged, slot, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bot_l[i] -= tmp_l[i];
        bot_r[i] -= tmp_r[i];
    }
    reduce_fragment<Save, 1, 0>(bot_l, b0, b1, warp, lane, work.mins);
    reduce_fragment<Save, 1, 1>(bot_r, b0, b1, warp, lane, work.mins);
    __syncthreads();

    if (tid < Sites) {
        const int y = by + tid / TX;
        const int col = bx + tid % TX;
        if (y >= oh || col >= ow) return;

        Pick p{work.mins.value[0][tid], 0};
        if constexpr (Save) p.channel = work.mins.channel[tid];
        #pragma unroll
        for (int g = 1; g < Warps; ++g) {
            Pick q{work.mins.value[g][tid], 0};
            if constexpr (Save) q.channel = work.mins.channel[g * Sites + tid];
            p = min_left<Save>(p, q);
        }
        const int64_t i = (int64_t(n) * oh + y) * ow + col;
        write_result<Save>(p, i, out, first, winner);
    }
}

// Fuse the two tanh derivatives and the winner scatter. Write the dense
// NCHW gradient directly, including zeros, without an int64 index tensor.
template <bool Contiguous>
__global__ void expand_grad(
    const float* __restrict__ grad, const float* __restrict__ out,
    const float* __restrict__ first, const int* __restrict__ winner,
    float* __restrict__ grad_conv,
    int64_t plane, int64_t width, int64_t sn, int64_t sy, int64_t sx) {
    constexpr int Span = 64;
    __shared__ float values[Span];
    __shared__ int channels[Span];
    const int t = threadIdx.x;
    const int col = t & (Span - 1);
    const int64_t n = blockIdx.y;

    for (int64_t start = int64_t(blockIdx.x) * Span; start < plane;
         start += int64_t(gridDim.x) * Span) {
        const int64_t site = start + col;
        if (t < Span && site < plane) {
            const int64_t i = n * plane + site;
            int64_t gi = i;
            if constexpr (!Contiguous) {
                const int64_t y = site / width;
                gi = n * sn + y * sy + (site - y * width) * sx;
            }
            const float a = out[i];
            const float b = first[i];
            float v = grad[gi] * __fmaf_rn(-a, a, 1.0f);
            v *= __fmaf_rn(-b, b, 1.0f);
            values[col] = v;
            channels[col] = winner[i];
        }
        __syncthreads();

        if (site < plane) {
            const float v = values[col];
            const int c = channels[col];
            float* dst = grad_conv + n * CO * plane + site;
            #pragma unroll
            for (int k = t / Span; k < CO; k += Threads / Span)
                dst[int64_t(k) * plane] = k == c ? v : 0.0f;
        }
        __syncthreads();
    }
}

}  // namespace

std::vector<at::Tensor> winograd_forward(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
    bool save) {
    TORCH_CHECK(x.is_cuda() && w.device() == x.device() &&
                bias.device() == x.device(), "expected tensors on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                w.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && x.size(1) == CI &&
                w.dim() == 4 && w.size(0) == CO && w.size(1) == CI &&
                w.size(2) == 3 && w.size(3) == 3 &&
                bias.dim() == 1 && bias.size(0) == CO,
                "expected a 16-to-64, 3x3 convolution");
    TORCH_CHECK(x.size(0) <= 65535 &&
                x.size(2) >= 3 && x.size(2) <= 65535 * TY + 2 &&
                x.size(3) >= 3 && x.size(3) <= INT_MAX - TX,
                "shape exceeds Winograd grid limits");
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8,
                "expected SM80 or newer");

    const int ih = x.size(2);
    const int iw = x.size(3);
    const int oh = ih - 2;
    const int ow = iw - 2;
    const std::vector<int64_t> shape{x.size(0), 1, oh, ow};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winner;
    if (save) {
        first = at::empty(shape, x.options());
        winner = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto xc = x.contiguous();
        const auto wc = w.contiguous();
        const auto bc = bias.contiguous();
        auto storage = at::empty(
            {4 * FilterCount + Warps}, x.options().dtype(at::kInt));
        int* p = storage.data_ptr<int>();
        auto* packed = reinterpret_cast<uint4*>(p);
        int* bad = p + 4 * FilterCount;
        const auto stream =
            c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

        // Repack on every call so updated weights are always visible.
        pack_filters<<<4 * Warps, 32, 0, stream>>>(
            wc.data_ptr<float>(), packed, bad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const dim3 grid((ow + TX - 1) / TX, (oh + TY - 1) / TY, x.size(0));
        const float* xp = xc.data_ptr<float>();
        const float* wp = wc.data_ptr<float>();
        const float* bp = bc.data_ptr<float>();
        float* op = out.data_ptr<float>();
        if (save) {
            winograd_conv<true><<<grid, Threads, 0, stream>>>(
                xp, wp, bp, packed, bad, op, first.data_ptr<float>(),
                winner.data_ptr<int>(), ih, iw);
        } else {
            winograd_conv<false><<<grid, Threads, 0, stream>>>(
                xp, wp, bp, packed, bad, op, nullptr, nullptr, ih, iw);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save) return {out, first, winner};
    return {out};
}

at::Tensor winograd_grad_conv(
    const at::Tensor& grad, const at::Tensor& out,
    const at::Tensor& first, const at::Tensor& winner) {
    const c10::cuda::CUDAGuard guard(out.device());
    auto result = at::empty(
        {out.size(0), CO, out.size(2), out.size(3)}, out.options());
    if (out.numel() == 0) return result;

    const int64_t width = out.size(3);
    const int64_t plane = out.size(2) * width;
    const dim3 grid(std::min<int64_t>((plane + 63) / 64, 65535), out.size(0));
    const auto stream =
        c10::cuda::getCurrentCUDAStream(out.get_device()).stream();

    const float* gp = grad.data_ptr<float>();
    const float* op = out.data_ptr<float>();
    const float* fp = first.data_ptr<float>();
    const int* wp = winner.data_ptr<int>();
    float* rp = result.data_ptr<float>();
    if (grad.is_contiguous()) {
        expand_grad<true><<<grid, Threads, 0, stream>>>(
            gp, op, fp, wp, rp, plane, width, 0, 0, 0);
    } else {
        expand_grad<false><<<grid, Threads, 0, stream>>>(
            gp, op, fp, wp, rp, plane, width,
            grad.stride(0), grad.stride(2), grad.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
"""


_ext = load_inline(
    name="a100_winograd_f2_swizzled_min_tanh",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["winograd_forward", "winograd_grad_conv"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class _WinogradMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        out, first, winner = _ext.winograd_forward(x, weight, bias, True)
        ctx.save_for_backward(x, weight, out, first, winner)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, out, first, winner = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad

        grad_conv = _ext.winograd_grad_conv(grad_out, out, first, winner)
        grad_bias = grad_conv.sum(dim=(0, 2, 3)) if need_b else None
        grad_x = grad_weight = None
        if need_x or need_w:
            grad_x, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_conv, x, weight, None,
                (1, 1), (0, 0), (1, 1), False, (0, 0), 1,
                (need_x, need_w, False),
            )
        return grad_x, grad_weight, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        c = self.conv
        w, b = c.weight, c.bias
        eligible = (
            x.is_cuda
            and x.ndim == 4
            and x.dtype == torch.float32
            and w.dtype == x.dtype
            and w.device == x.device
            and b is not None
            and b.dtype == x.dtype
            and b.device == x.device
            and x.shape[1] == 16
            and tuple(w.shape) == (64, 16, 3, 3)
            and c.stride == (1, 1)
            and c.padding == (0, 0)
            and c.dilation == (1, 1)
            and c.groups == 1
            and x.shape[0] <= 65535
            and 3 <= x.shape[2] <= 65535 * 4 + 2
            and 3 <= x.shape[3] <= (1 << 31) - 1 - 16
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        )
        if not eligible:
            return c(x).min(dim=1, keepdim=True).values.tanh().tanh()

        if torch.is_grad_enabled() and (
            x.requires_grad or w.requires_grad or b.requires_grad
        ):
            return _WinogradMinTanh.apply(x, w, b)
        return _ext.winograd_forward(x, w, b, False)[0]
