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
#include <cstdint>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kIn = 16;
constexpr int kOut = 64;
constexpr int kWinThreads = 128;
constexpr int kPairs = 16;
constexpr int kPanels = 2;
constexpr int kTileWidth = 2 * kPairs;
constexpr int kTileHeight = 2 * kPanels;
constexpr int kTransforms = 16;
constexpr int kPacked = kTransforms * kIn * kOut;

constexpr int kRawRows = kTileHeight + 2;
constexpr int kRawRow = kTileWidth + 2;
constexpr int kRawChannel = kRawRows * kRawRow + 1;
constexpr int kSpatialRow = kTileWidth / 2;  // float2 entries
constexpr int kSpatialPitch = kTileHeight * kSpatialRow + 4;
constexpr int kInputPanel = kTransforms * kIn * kPairs;

static_assert(kTileWidth * kTileHeight == kWinThreads);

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
    // Preserve the first equal value and the first NaN in channel order.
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

// Retain the general-geometry path and the nonfinite repair.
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

__device__ __forceinline__ void mma(
    float4& d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float filter_transform(
    float a, float b, float c, int t) {
    if (t == 0) return a;
    if (t == 3) return c;
    return 0.5f * ((a + c) + (t == 1 ? b : -b));
}

__global__ void pack_winograd_weights(const float* weight, uint2* packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kPacked) return;

    const int lane = i & 31;
    const int reg = (i >> 5) & 3;
    const int oc_group = (i >> 7) & 3;
    const int k_group = (i >> 9) & 1;
    const int t = i >> 10;
    const int u = t >> 2;
    const int v = t & 3;
    const int oc = 16 * oc_group + (lane >> 2) + 8 * (reg & 1);
    const int ic = 8 * k_group + (lane & 3) + 4 * (reg >> 1);
    const float* w = weight + (oc * kIn + ic) * 9;

    const float a = filter_transform(w[0], w[3], w[6], u);
    const float b = filter_transform(w[1], w[4], w[7], u);
    const float c = filter_transform(w[2], w[5], w[8], u);
    packed[i] = split(filter_transform(a, b, c, v));
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__device__ __forceinline__ float4 horizontal(const float* row) {
    const float a = row[0], b = row[1], c = row[2], d = row[3];
    return make_float4(a - c, b + c, c - b, b - d);
}

__device__ __forceinline__ void store_input_transform(
    uint2* dst, int u, int ic, int p, float4 v) {
    dst += ((4 * u) * kIn + ic) * kPairs + (p ^ ((ic & 3) << 2));
    constexpr int pitch = kIn * kPairs;
    dst[0 * pitch] = split(v.x);
    dst[1 * pitch] = split(v.y);
    dst[2 * pitch] = split(v.z);
    dst[3 * pitch] = split(v.w);
}

__device__ __forceinline__ void store_input_panel(
    uint2* dst, int ic, int p, float4 h0, float4 h1, float4 h2, float4 h3) {
    store_input_transform(dst, 0, ic, p, sub4(h0, h2));
    store_input_transform(dst, 1, ic, p, add4(h1, h2));
    store_input_transform(dst, 2, ic, p, sub4(h2, h1));
    store_input_transform(dst, 3, ic, p, sub4(h1, h3));
}

struct Fragments {
    float4 f[kPanels][2];
};

__device__ __forceinline__ void add_to(Fragments& a, const Fragments& b) {
    #pragma unroll
    for (int panel = 0; panel < kPanels; ++panel) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            a.f[panel][j] = add4(a.f[panel][j], b.f[panel][j]);
        }
    }
}

__device__ __forceinline__ void sub_from(Fragments& a, const Fragments& b) {
    #pragma unroll
    for (int panel = 0; panel < kPanels; ++panel) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            a.f[panel][j] = sub4(a.f[panel][j], b.f[panel][j]);
        }
    }
}

__device__ __forceinline__ Fragments winograd_product(
    const uint2* packed, const uint2* in, int t, int warp, int lane) {
    const int lk = lane & 3;
    const int lg = lane >> 2;
    Fragments hi{}, correction{};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint2* a = packed + t * 1024 + k * 512 + warp * 128 + lane;
        const uint2 a0 = __ldg(a);
        const uint2 a1 = __ldg(a + 32);
        const uint2 a2 = __ldg(a + 64);
        const uint2 a3 = __ldg(a + 96);
        const uint2* b = in + (t * kIn + 8 * k + lk) * kPairs;

        // Each A fragment serves both column groups in both panels.
        #pragma unroll
        for (int panel = 0; panel < kPanels; ++panel) {
            const uint2* bp = b + panel * kInputPanel;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int p = (8 * j + lg) ^ (lk << 2);
                const uint2 b0 = bp[p];
                const uint2 b1 = bp[p + 4 * kPairs];
                mma(hi.f[panel][j], a0.x, a1.x, a2.x, a3.x, b0.x, b1.x);
                mma(correction.f[panel][j],
                    a0.y, a1.y, a2.y, a3.y, b0.x, b1.x);
                mma(correction.f[panel][j],
                    a0.x, a1.x, a2.x, a3.x, b0.y, b1.y);
            }
        }
    }
    add_to(hi, correction);
    return hi;
}

struct WinogradInput {
    float raw[kIn * kRawChannel];
    uint2 transformed[kPanels * kInputPanel];
};

union WinogradShared {
    WinogradInput input;
    float2 spatial[kOut * kSpatialPitch];
};

static_assert(sizeof(WinogradShared) == 78656);

__device__ __forceinline__ void stage_row(
    float* raw, const float* x, int64_t plane, int64_t height, int64_t width,
    int64_t r0, int64_t s0, int row, int lane) {
    const int64_t r = r0 + row;
    const int64_t s = s0 + lane;
    const bool valid = r < height && s < width;
    float* dst = raw + row * kRawRow;
    const int64_t row_offset = r * width + s0;

    #pragma unroll 4
    for (int ic = 0; ic < kIn; ++ic) {
        float value = 0.f;
        if (valid) value = x[ic * plane + row_offset + lane];
        dst[ic * kRawChannel + lane] = value;
    }

    const int halo_ic = lane >> 1;
    const int halo_col = kTileWidth + (lane & 1);
    float halo = 0.f;
    if (r < height && s0 + halo_col < width) {
        halo = x[halo_ic * plane + row_offset + halo_col];
    }
    dst[halo_ic * kRawChannel + halo_col] = halo;
}

__device__ __forceinline__ void store_spatial_row(
    float2* spatial, const Fragments& left, const Fragments& right,
    int oc, int lane_k, int panel, int row) {
    // Each float2 holds two adjacent tiles at the same output-column parity.
    const int base = oc * kSpatialPitch + row * kSpatialRow + lane_k;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 l = left.f[panel][j];
        const float4 r = right.f[panel][j];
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
    const uint2* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto& shared = *reinterpret_cast<WinogradShared*>(smem);
    __shared__ float shared_bias[kOut];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.z;
    const int64_t r0 = int64_t(blockIdx.y) * kTileHeight;
    const int64_t s0 = int64_t(blockIdx.x) * kTileWidth;
    const int64_t plane = g.h * g.w;
    const float* xn = x + int64_t(n) * kIn * plane;

    if (tid < kOut) shared_bias[tid] = bias[tid];

    stage_row(shared.input.raw, xn, plane, g.h, g.w, r0, s0, warp, lane);
    if (warp < 2) {
        stage_row(shared.input.raw, xn, plane, g.h, g.w, r0, s0, warp + 4, lane);
    }
    __syncthreads();

    const int p = tid & (kPairs - 1);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ic = (tid >> 4) + 8 * j;
        const float* src = shared.input.raw + ic * kRawChannel + 2 * p;
        const float4 h2 = horizontal(src + 2 * kRawRow);
        const float4 h3 = horizontal(src + 3 * kRawRow);
        uint2* dst = shared.input.transformed;
        store_input_panel(dst, ic, p,
            horizontal(src), horizontal(src + kRawRow), h2, h3);
        store_input_panel(dst + kInputPanel, ic, p,
            h2, h3, horizontal(src + 4 * kRawRow),
            horizontal(src + 5 * kRawRow));
    }
    __syncthreads();

    // Invert one transform row at a time. Updating left and right in place
    // keeps m2 out of the live set during the fourth product.
    Fragments top_l{}, top_r{}, bot_l{}, bot_r{};
    #pragma unroll 1
    for (int u = 0; u < 4; ++u) {
        const uint2* in = shared.input.transformed;
        const int t = 4 * u;
        auto left = winograd_product(packed, in, t, warp, lane);
        auto right = winograd_product(packed, in, t + 1, warp, lane);
        add_to(left, right);
        {
            const auto m2 = winograd_product(packed, in, t + 2, warp, lane);
            add_to(left, m2);
            sub_from(right, m2);
        }
        sub_from(right, winograd_product(packed, in, t + 3, warp, lane));

        if (u == 0) {
            top_l = left;
            top_r = right;
        } else if (u == 1) {
            add_to(top_l, left);
            add_to(top_r, right);
            bot_l = left;
            bot_r = right;
        } else if (u == 2) {
            add_to(top_l, left);
            add_to(top_r, right);
            sub_from(bot_l, left);
            sub_from(bot_r, right);
        } else {
            sub_from(bot_l, left);
            sub_from(bot_r, right);
        }
    }

    // No warp may overwrite the union before all B-fragment reads finish.
    __syncthreads();
    const int oc = 16 * warp + (lane >> 2);
    #pragma unroll
    for (int panel = 0; panel < kPanels; ++panel) {
        store_spatial_row(shared.spatial, top_l, top_r, oc, lane & 3,
                          panel, 2 * panel);
        store_spatial_row(shared.spatial, bot_l, bot_r, oc, lane & 3,
                          panel, 2 * panel + 1);
    }
    __syncthreads();

    const int local_row = tid / kTileWidth;
    const int local_col = tid % kTileWidth;
    const int64_t r = r0 + local_row;
    const int64_t s = s0 + local_col;
    if (r < g.oh && s < g.ow) {
        const int pair = local_col >> 1;
        const int q = kSpatialRow * local_row + 8 * (local_col & 1) + (pair >> 1);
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

template <bool Save>
void configure_winograd(int device) {
    // The caller holds the device guard. Cache successful configuration per
    // device and specialization, without taking a lock on the steady-state path.
    static std::mutex mutex;
    static std::unordered_set<int> configured;
    static thread_local int last_device = -1;
    if (last_device == device) return;

    const std::lock_guard<std::mutex> lock(mutex);
    if (configured.find(device) == configured.end()) {
        constexpr int dynamic_bytes = sizeof(WinogradShared);
        int max_optin = 0;
        cudaFuncAttributes attr{};
        C10_CUDA_CHECK(cudaDeviceGetAttribute(
            &max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, winograd_forward<Save>));
        TORCH_CHECK(
            size_t(dynamic_bytes) + attr.sharedSizeBytes <= size_t(max_optin),
            "4x32 Winograd requires ", dynamic_bytes, " dynamic and ",
            attr.sharedSizeBytes, " static shared-memory bytes per block");

        C10_CUDA_CHECK(cudaFuncSetAttribute(
            winograd_forward<Save>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            dynamic_bytes));
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            winograd_forward<Save>, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        configured.insert(device);
    }
    last_device = device;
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
        g.n <= 65535 && g.oh <= int64_t(kTileHeight) * 65535 &&
        g.ow <= INT_MAX && x.is_contiguous() && weight.is_contiguous();

    if (!tiled) {
        direct_forward<Save><<<grid_size(out.numel()), kThreads, 0, stream>>>(
            xp, wp, bp, op, fp, ip, g, out.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    configure_winograd<Save>(x.get_device());

    // Repack on the current stream so parameter edits are visible.
    auto storage = at::empty({2 * kPacked}, weight.options().dtype(at::kInt));
    auto* packed = reinterpret_cast<uint2*>(storage.data_ptr<int>());
    pack_winograd_weights<<<
        (kPacked + kThreads - 1) / kThreads, kThreads, 0, stream
    >>>(wp, packed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid(
        static_cast<unsigned>((g.ow + kTileWidth - 1) / kTileWidth),
        static_cast<unsigned>((g.oh + kTileHeight - 1) / kTileHeight),
        static_cast<unsigned>(g.n));
    winograd_forward<Save><<<grid, kWinThreads, sizeof(WinogradShared), stream>>>(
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
    name="a100_fused_conv_min_double_tanh_winograd_4x32_v1",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_forward", "make_conv_grad"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-lineinfo"] + (
        ["-Xptxas=-v"] if _report_ptxas else []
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
    # Target-GPU timings and spill counts must be measured on the A100.
    # WINOGRAD_PTXAS_VERBOSE=1 reports register and spill usage at build time.
    # WINOGRAD_PROFILE=1 also measures the fused kernel without the weight pack.
    #
    # To inspect achieved occupancy and memory traffic with Nsight Compute,
    # skip the three small inference launches and capture the first large tile grid:
    # ncu --kernel-name-base function --kernel-name 'regex:.*winograd_forward.*' \
    #     --launch-skip 3 --launch-count 1 --section LaunchStats \
    #     --section Occupancy --section SchedulerStats \
    #     --section MemoryWorkloadAnalysis --section SourceCounters python model.py
    # The packed-weight loads are the four __ldg calls in winograd_product.
    # 8 GiB is the analytical request volume for the large grid, not DRAM traffic.

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()

    def reference(inp):
        return model.conv(inp).min(dim=1, keepdim=True).values.tanh().tanh()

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

    def profile_winograd(inp, iterations=12):
        from torch.profiler import ProfilerActivity, profile

        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(iterations):
                model(inp)
            torch.cuda.synchronize()

        times_us = [
            event.device_time_total
            for event in prof.events()
            if event.device_type.name == "CUDA" and "winograd_forward" in event.name
        ]
        if times_us:
            kernel_ms = sum(times_us) / (1000.0 * len(times_us))
            print(f"Winograd kernel only: {kernel_ms:.3f} ms "
                  f"({5.47 / kernel_ms:.2f}x vs. 5.47 ms)")
        else:
            print("Profiler did not record the Winograd kernel.")

    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        # 13x35 is the supplied odd case; 15 and 17 straddle a multiple of four.
        for oh in (13, 15, 17):
            odd = torch.rand(2, 16, oh + 2, 37, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(
                model(odd), reference(odd), rtol=1e-5, atol=2e-6
            )

        x = torch.rand(128, 16, 256, 256, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(model(x), reference(x), rtol=1e-5, atol=2e-6)
        ref_ms = time_cuda(lambda: reference(x))
        total_ms = time_cuda(lambda: model(x))
        print(f"Reference FP32: {ref_ms:.3f} ms/forward")
        print(f"4x32 Winograd, including weight pack: {total_ms:.3f} ms/forward "
              f"({6.22 / total_ms:.2f}x vs. 6.22 ms)")
        if os.environ.get("WINOGRAD_PROFILE") == "1":
            profile_winograd(x)
        del x

    conv = model.conv
    args = (conv.stride, conv.padding, conv.dilation, conv.groups)
    with torch.backends.cudnn.flags(allow_tf32=False):
        with torch.no_grad():
            # Alternate the winning channel with a gap of at least 0.4375.
            conv.weight.zero_()
            conv.weight[0, 0, 1, 1] = 0.5
            conv.weight[1, 0, 1, 1] = -0.5
            conv.bias.fill_(1.0)
            conv.bias[0] = 0.03125
            conv.bias[1] = -0.03125

        for oh in (13, 15, 17):
            with torch.no_grad():
                x_grad = torch.rand(
                    2, 16, oh + 2, 37, device="cuda", dtype=torch.float32
                )
                x_grad[:, 0].copy_(
                    torch.randint(0, 2, (2, oh + 2, 37), device="cuda").float() - 0.5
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
            y = model(x_grad)
            y_ref = reference(x_grad)
            dy = torch.randn(
                2, 1, 35, oh, device="cuda", dtype=torch.float32
            ).transpose(-1, -2)
            inputs = (x_grad, conv.weight, conv.bias)
            grads = torch.autograd.grad(y, inputs, dy)
            grads_ref = torch.autograd.grad(y_ref, inputs, dy)
            for actual, expected in zip(grads, grads_ref):
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    print("Forward, saved winners, and first-order gradient checks passed.")
