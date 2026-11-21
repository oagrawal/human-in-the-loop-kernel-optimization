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
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kTileWidth = 32;
constexpr int kTileHeight = 2;
constexpr int kPositions = kTileWidth * kTileHeight;
constexpr int kFragments = kTileWidth / 8;
constexpr int kInputRows = kTileHeight + 2;
constexpr int kIn = 16;
constexpr int kOut = 64;
constexpr int kPacked = 9 * kIn * kOut;

constexpr int kInputPitch = 36;
constexpr int kInputRowStride = kIn * kInputPitch;
constexpr int kOutputPitch = 72;
constexpr int kMainLoadThreads = kInputRows * kTileWidth;

static_assert(kMainLoadThreads + kInputRows * kIn * 2 == kThreads,
              "staging must assign one thread per main column or halo value");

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
    // Preserve the first tie and the first NaN in channel order.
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

// Existing general FP32 path and nonfinite-accumulator recomputation.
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

// Layout matches the A operands of m16n8k8 TF32 MMA.
__global__ void pack_weights(const float* weight, uint2* packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kPacked) return;
    const int lane = i & 31;
    const int reg = (i >> 5) & 3;
    const int oc_group = (i >> 7) & 3;
    const int k_group = (i >> 9) & 1;
    const int tap = i >> 10;
    const int oc = 16 * oc_group + (lane >> 2) + 8 * (reg & 1);
    const int ic = 8 * k_group + (lane & 3) + 4 * (reg >> 1);
    packed[i] = split(weight[(oc * kIn + ic) * 9 + tap]);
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

union SharedTile {
    uint2 input[kInputRows * kInputRowStride];
    float2 output[kOut * (kOutputPitch / 2)];
};
static_assert(sizeof(SharedTile) == 18432, "unexpected shared tile size");

template <bool Save, bool Fixed256>
__global__ __launch_bounds__(kThreads, 2) void tiled_forward(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const uint2* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
    __shared__ SharedTile tile;
    __shared__ float shared_bias[kOut];

    const int tid = threadIdx.x;
    const int n = blockIdx.z;
    const int r0 = int(blockIdx.y) * kTileHeight;
    const int64_t s0 = int64_t(blockIdx.x) * kTileWidth;
    const int64_t width = Fixed256 ? 256 : g.w;
    const int64_t in_plane = Fixed256 ? 65536 : g.h * g.w;
    const int64_t out_width = Fixed256 ? 254 : g.ow;
    const int64_t out_height = Fixed256 ? 254 : g.oh;
    const int64_t image = int64_t(n) * kIn * in_plane;

    if (tid < kOut) shared_bias[tid] = bias[tid];

    // Warps 0–3 load the main columns, one warp per input row.
    // Warps 4–7 load the two right-halo columns for all channels.
    if (tid < kMainLoadThreads) {
        const int load_row = tid >> 5;
        const int load_col = tid & 31;
        const int iy = r0 + load_row;
        const int64_t ix = s0 + load_col;
        const bool valid = Fixed256 || (iy < g.h && ix < width);
        const int64_t src = image + int64_t(iy) * width + ix;
        uint2* dst = tile.input + load_row * kInputRowStride + load_col;

        #pragma unroll
        for (int ic = 0; ic < kIn; ++ic) {
            uint2 pair = make_uint2(0, 0);
            if (valid) pair = split(x[src + int64_t(ic) * in_plane]);
            dst[ic * kInputPitch] = pair;
        }
    } else {
        const int halo_tid = tid - kMainLoadThreads;
        const int halo_row = halo_tid >> 5;
        const int halo_ic = (halo_tid >> 1) & (kIn - 1);
        const int halo_col = kTileWidth + (halo_tid & 1);
        const int hy = r0 + halo_row;
        const int64_t hx = s0 + halo_col;
        const bool valid_halo = Fixed256
            ? blockIdx.x < (256 / kTileWidth - 1)
            : (hy < g.h && hx < width);
        uint2 pair = make_uint2(0, 0);
        if (valid_halo) {
            pair = split(x[image + int64_t(halo_ic) * in_plane +
                           int64_t(hy) * width + hx]);
        }
        tile.input[halo_row * kInputRowStride +
                   halo_ic * kInputPitch + halo_col] = pair;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_group = lane >> 2;
    const int lane_k = lane & 3;
    const int oc_group = warp & 3;
    const int q = warp >> 2;

    // 16 output channels and four 8-position fragments per warp.
    float4 hi[kFragments], correction[kFragments];
    #pragma unroll
    for (int j = 0; j < kFragments; ++j) {
        hi[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        correction[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    #pragma unroll 1
    for (int kh = 0; kh < 3; ++kh) {
        const uint2* in_row = tile.input + (q + kh) * kInputRowStride;
        #pragma unroll 1
        for (int kw = 0; kw < 3; ++kw) {
            const int tap = kh * 3 + kw;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint2* a = packed + tap * 1024 + k * 512 +
                                 oc_group * 128 + lane;
                const uint2 a0 = __ldg(a);
                const uint2 a1 = __ldg(a + 32);
                const uint2 a2 = __ldg(a + 64);
                const uint2 a3 = __ldg(a + 96);
                const uint2* in = in_row + (8 * k + lane_k) * kInputPitch +
                                  lane_group + kw;

                #pragma unroll
                for (int j = 0; j < kFragments; ++j) {
                    const uint2 b0 = in[8 * j];
                    const uint2 b1 = in[8 * j + 4 * kInputPitch];
                    mma(hi[j], a0.x, a1.x, a2.x, a3.x, b0.x, b1.x);
                    mma(correction[j], a0.y, a1.y, a2.y, a3.y, b0.x, b1.x);
                    mma(correction[j], a0.x, a1.x, a2.x, a3.x, b0.y, b1.y);
                }
            }
        }
    }

    // All input reads must finish before reusing the shared storage.
    __syncthreads();

    const int oc = oc_group * 16 + lane_group;
    const int store = oc * (kOutputPitch / 2) + q * (kTileWidth / 2) + lane_k;
    #pragma unroll
    for (int j = 0; j < kFragments; ++j) {
        tile.output[store + j * 4] = make_float2(
            __fadd_rn(hi[j].x, correction[j].x),
            __fadd_rn(hi[j].y, correction[j].y));
        tile.output[store + j * 4 + 8 * (kOutputPitch / 2)] = make_float2(
            __fadd_rn(hi[j].z, correction[j].z),
            __fadd_rn(hi[j].w, correction[j].w));
    }
    __syncthreads();

    // Shared slots 0..31 belong to row r0; slots 32..63 to row r0+1.
    const int r = r0 + (tid >> 5);
    const int64_t s = s0 + (tid & 31);
    if (tid < kPositions && (Fixed256 || r < out_height) && s < out_width) {
        MinResult lo{CUDART_INF_F, 0};
        MinResult high{CUDART_INF_F, 32};
        unsigned nonfinite = 0;

        #pragma unroll 4
        for (int c = 0; c < 32; ++c) {
            const float2 a = tile.output[c * (kOutputPitch / 2) + (tid >> 1)];
            const float2 b = tile.output[(c + 32) * (kOutputPitch / 2) + (tid >> 1)];
            const float av = (tid & 1) ? a.y : a.x;
            const float bv = (tid & 1) ? b.y : b.x;
            nonfinite |= unsigned(!isfinite(av)) | unsigned(!isfinite(bv));
            update<Save>(lo, __fadd_rn(av, shared_bias[c]), c);
            update<Save>(high, __fadd_rn(bv, shared_bias[c + 32]), c + 32);
        }
        update<Save>(lo, high.value, high.channel);
        if (nonfinite) {
            lo = direct_position<Save>(x, weight, bias, g, n, r, s);
        }
        const int64_t index = (int64_t(n) * out_height + r) * out_width + s;
        finish<Save>(lo, index, out, first, winners);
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

    // Repack on the current stream so parameter edits remain visible.
    auto storage = at::empty({2 * kPacked}, weight.options().dtype(at::kInt));
    auto* packed = reinterpret_cast<uint2*>(storage.data_ptr<int>());
    pack_weights<<<(kPacked + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        wp, packed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 grid(
        static_cast<unsigned>((g.ow + kTileWidth - 1) / kTileWidth),
        static_cast<unsigned>((g.oh + kTileHeight - 1) / kTileHeight),
        static_cast<unsigned>(g.n));
    if (g.h == 256 && g.w == 256) {
        tiled_forward<Save, true><<<grid, kThreads, 0, stream>>>(
            xp, wp, packed, bp, op, fp, ip, g);
    } else {
        tiled_forward<Save, false><<<grid, kThreads, 0, stream>>>(
            xp, wp, packed, bp, op, fp, ip, g);
    }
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


# On a fresh verbose build, inspect tiled_forward<false, true> in the
# ptxas report for registers per thread and spill loads/stores.
_ptxas_verbose = os.environ.get("FUSED_CONV_PTXAS_VERBOSE") == "1"
_ext = load_inline(
    name="a100_fused_conv_min_double_tanh_2x32_v1",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_forward", "make_conv_grad"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"] + (["-Xptxas=-v"] if _ptxas_verbose else []),
    verbose=_ptxas_verbose,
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
    # Usage: FUSED_CONV_PTXAS_VERBOSE=1 python this_file.py [old_module_name]
    # The optional old module is used only for standalone verification.
    import importlib
    import sys

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    conv = model.conv
    args = (conv.stride, conv.padding, conv.dilation, conv.groups)
    old_module = importlib.import_module(sys.argv[1]) if len(sys.argv) > 1 else None
    old_model = None
    if old_module is not None:
        old_model = old_module.ModelNew(16, 64, 3).cuda().eval()
        old_model.load_state_dict(model.state_dict())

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

    def time_tiled_kernel(fn, iterations=10):
        # Profile separately so collection overhead is not part of the
        # CUDA-event end-to-end measurement.
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        ) as prof:
            for _ in range(iterations):
                fn()
            torch.cuda.synchronize()
        samples_us = [
            event.device_time_total
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and "tiled_forward" in event.name
        ]
        if len(samples_us) != iterations:
            raise RuntimeError(
                f"Expected {iterations} tiled_forward kernel events, got {len(samples_us)}"
            )
        return sum(samples_us) / (1000.0 * len(samples_us))

    with torch.backends.cudnn.flags(allow_tf32=False):
        # Widths 33/34/35 exercise 31/32/33 output columns. Odd heights
        # exercise the final half-height tile.
        for h, w in (
            (3, 3), (7, 33), (9, 34), (11, 35),
            (8, 66), (9, 67), (11, 131), (256, 256),
        ):
            x = torch.rand(1, 16, h, w, device="cuda", requires_grad=True)
            y = model(x)
            dense = conv(x)
            reference = dense.min(dim=1, keepdim=True).values.tanh().tanh()

            with torch.no_grad():
                saved_out, first, winner = _ext.fused_forward(
                    x, conv.weight, conv.bias, *args, True
                )
                inference_out = model(x)
                top, indices = dense.topk(2, dim=1, largest=False)
                stable = top[:, 1:2] - top[:, :1] > 5e-6

                torch.testing.assert_close(y, reference, rtol=1e-5, atol=2e-6)
                torch.testing.assert_close(saved_out, y, rtol=0, atol=0)
                torch.testing.assert_close(inference_out, y, rtol=0, atol=0)
                torch.testing.assert_close(first, top[:, :1].tanh(), rtol=1e-5, atol=2e-6)
                torch.testing.assert_close(winner.long()[stable], indices[:, :1][stable])

                if old_model is not None:
                    old_saved = old_module._ext.fused_forward(
                        x, old_model.conv.weight, old_model.conv.bias, *args, True
                    )
                    for new, old in zip((saved_out, first, winner), old_saved):
                        torch.testing.assert_close(new, old, rtol=0, atol=0)

            # The cuDNN reference can choose a different winner near a tie.
            grad = torch.randn_like(y)
            if old_model is not None:
                grad_old_test = grad.transpose(-1, -2).contiguous().transpose(-1, -2)
                new_grads = torch.autograd.grad(
                    y, (x, conv.weight, conv.bias), grad_old_test, retain_graph=True
                )
                old_grads = torch.autograd.grad(
                    old_model(x), (x, old_model.conv.weight, old_model.conv.bias),
                    grad_old_test,
                )
                for new, old in zip(new_grads, old_grads):
                    torch.testing.assert_close(new, old, rtol=3e-5, atol=2e-5)

            grad = (grad * stable).transpose(-1, -2).contiguous().transpose(-1, -2)
            actual_grads = torch.autograd.grad(y, (x, conv.weight, conv.bias), grad)
            ref_grads = torch.autograd.grad(reference, (x, conv.weight, conv.bias), grad)
            for actual, expected in zip(actual_grads, ref_grads):
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-5)

        with torch.inference_mode():
            x = torch.rand(128, 16, 256, 256, device="cuda")

            def reference_forward():
                return conv(x).min(dim=1, keepdim=True).values.tanh().tanh()

            expected = reference_forward()
            actual = model(x)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            if old_model is not None:
                torch.testing.assert_close(actual, old_model(x), rtol=0, atol=0)
            del actual, expected

            reference_ms = time_cuda(reference_forward)
            if old_model is not None:
                old_ms = time_cuda(lambda: old_model(x))
            new_ms = time_cuda(lambda: model(x))
            print(f"cuDNN FP32 reference: {reference_ms:.3f} ms/forward")
            if old_model is not None:
                print(f"Old build including packing: {old_ms:.3f} ms/forward")
            print(
                f"2x32 including packing: {new_ms:.3f} ms/forward "
                f"(supplied baseline 6.12 ms; delta {new_ms - 6.12:+.3f} ms)"
            )

            if old_model is not None:
                old_kernel_ms = time_tiled_kernel(lambda: old_model(x))
                print(f"Old tiled_forward: {old_kernel_ms:.3f} ms/launch")
            kernel_ms = time_tiled_kernel(lambda: model(x))
            print(
                f"2x32 tiled_forward: {kernel_ms:.3f} ms/launch "
                f"(supplied baseline 5.90 ms; delta {kernel_ms - 5.90:+.3f} ms)"
            )
