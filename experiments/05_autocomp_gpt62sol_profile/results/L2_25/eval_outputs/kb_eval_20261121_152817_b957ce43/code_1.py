import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

at::Tensor implicit_conv_fp32(
    const at::Tensor& x, const at::Tensor& weight,
    int64_t sy, int64_t sx, int64_t py, int64_t px,
    int64_t dy, int64_t dx, int64_t groups);

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save);
"""

_CUDA = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

// Each block produces 64 channels x 64 columns for one image and output row.
// In each stage, the four warps share a 24 x 64 activation panel.
constexpr int kConvThreads = 128;
constexpr int kStage = 24;
constexpr int kWeightK = 144;
constexpr int kSpatial = 64;
constexpr int kPitch = 72;

struct __align__(32) ConvStage {
    float ah[64][kStage];
    float al[64][kStage];
    float bh[kStage][kPitch];
    float bl[kStage][kPitch];
};

union __align__(32) ConvScratch {
    ConvStage stage;
    float output[64][kPitch];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ float round_tf32(float x) {
    unsigned bits;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 split_tf32(float x) {
    const float hi = round_tf32(x);
    return make_float2(hi, round_tf32(__fsub_rn(x, hi)));
}

template <bool W256>
__device__ __forceinline__ float native_dot(
    const float* image_row, const float* filter,
    int channel, int col, int h, int w) {
    const int width = W256 ? 256 : w;
    const int64_t plane = int64_t(h) * width;
    const float* a = filter + channel * kWeightK;
    float sum = 0.0f;

    #pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        const float* b = image_row + c * plane + col;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int k = ky * 3 + kx;
                sum = __fmaf_rn(a[c * 9 + k], b[ky * width + kx], sum);
            }
        }
    }
    return sum;
}

#endif

template <bool W256>
__global__ __launch_bounds__(kConvThreads)
void conv_wmma(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int h, int w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wmma = nvcuda::wmma;
    using A = wmma::fragment<
        wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using B = wmma::fragment<
        wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major>;
    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 8, float>;

    __shared__ ConvScratch sm;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int width = W256 ? 256 : w;
    const int ow = width - 2;
    const int oh = h - 2;
    const int y = blockIdx.y;
    const int n = blockIdx.z;
    const int tile_x = int(blockIdx.x) * kSpatial;
    const int col = tile_x + 2 * lane;
    const int64_t plane = int64_t(h) * width;
    const float* image_row =
        x + int64_t(n) * 16 * plane + int64_t(y) * width;

    Acc main_acc[4], cross_acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::fill_fragment(main_acc[j], 0.0f);
        wmma::fill_fragment(cross_acc[j], 0.0f);
    }

    #pragma unroll 1
    for (int stage = 0; stage < 6; ++stage) {
        const int k0 = stage * kStage;

        // 384 aligned float4s: exactly three loads per thread.
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int v = tid + i * kConvThreads;
            const int m = v / 6;
            const int k = 4 * (v % 6);
            const float4 a = *reinterpret_cast<const float4*>(
                weight + m * kWeightK + k0 + k);
            const float2 a0 = split_tf32(a.x);
            const float2 a1 = split_tf32(a.y);
            const float2 a2 = split_tf32(a.z);
            const float2 a3 = split_tf32(a.w);
            *reinterpret_cast<float4*>(&sm.stage.ah[m][k]) =
                make_float4(a0.x, a1.x, a2.x, a3.x);
            *reinterpret_cast<float4*>(&sm.stage.al[m][k]) =
                make_float4(a0.y, a1.y, a2.y, a3.y);
        }

        // A stage contains eight (input channel, filter row) pairs.
        // Each warp fetches two pairs and reuses each load across the
        // three filter columns. The last lane fetches the right halo.
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = warp + 4 * i;
            const int patch = 8 * stage + row;
            const int c = patch / 3;
            const int ky = patch % 3;
            const float* src = image_row + c * plane + ky * width;

            float2 v;
            if constexpr (W256) {
                v = *reinterpret_cast<const float2*>(src + col);
            } else {
                v.x = col < width ? src[col] : 0.0f;
                v.y = col + 1 < width ? src[col + 1] : 0.0f;
            }
            const float2 ev = split_tf32(v.x);
            const float2 od = split_tf32(v.y);
            float2 next_ev = make_float2(
                __shfl_down_sync(0xffffffffu, ev.x, 1),
                __shfl_down_sync(0xffffffffu, ev.y, 1));
            float2 next_od = make_float2(
                __shfl_down_sync(0xffffffffu, od.x, 1),
                __shfl_down_sync(0xffffffffu, od.y, 1));

            if (lane == 31) {
                next_ev = split_tf32(col + 2 < width ? src[col + 2] : 0.0f);
                next_od = split_tf32(col + 3 < width ? src[col + 3] : 0.0f);
            }

            const bool even_valid = col < ow;
            const bool odd_valid = col + 1 < ow;
            const int p = 2 * lane;
            const int k = 3 * row;

            *reinterpret_cast<float2*>(&sm.stage.bh[k][p]) =
                make_float2(even_valid ? ev.x : 0.0f,
                            odd_valid ? od.x : 0.0f);
            *reinterpret_cast<float2*>(&sm.stage.bl[k][p]) =
                make_float2(even_valid ? ev.y : 0.0f,
                            odd_valid ? od.y : 0.0f);
            *reinterpret_cast<float2*>(&sm.stage.bh[k + 1][p]) =
                make_float2(even_valid ? od.x : 0.0f,
                            odd_valid ? next_ev.x : 0.0f);
            *reinterpret_cast<float2*>(&sm.stage.bl[k + 1][p]) =
                make_float2(even_valid ? od.y : 0.0f,
                            odd_valid ? next_ev.y : 0.0f);
            *reinterpret_cast<float2*>(&sm.stage.bh[k + 2][p]) =
                make_float2(even_valid ? next_ev.x : 0.0f,
                            odd_valid ? next_od.x : 0.0f);
            *reinterpret_cast<float2*>(&sm.stage.bl[k + 2][p]) =
                make_float2(even_valid ? next_ev.y : 0.0f,
                            odd_valid ? next_od.y : 0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kStage; k += 8) {
            A ah, al;
            wmma::load_matrix_sync(ah, &sm.stage.ah[16 * warp][k], kStage);
            wmma::load_matrix_sync(al, &sm.stage.al[16 * warp][k], kStage);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                B bh, bl;
                wmma::load_matrix_sync(bh, &sm.stage.bh[k][16 * j], kPitch);
                wmma::load_matrix_sync(bl, &sm.stage.bl[k][16 * j], kPitch);
                wmma::mma_sync(main_acc[j], ah, bh, main_acc[j]);
                wmma::mma_sync(cross_acc[j], al, bh, cross_acc[j]);
                wmma::mma_sync(cross_acc[j], ah, bl, cross_acc[j]);
            }
        }
        // The last iteration also protects the aliased epilogue storage.
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < main_acc[j].num_elements; ++i) {
            main_acc[j].x[i] =
                __fadd_rn(main_acc[j].x[i], cross_acc[j].x[i]);
        }
        wmma::store_matrix_sync(
            &sm.output[16 * warp][16 * j], main_acc[j],
            kPitch, wmma::mem_row_major);
    }
    __syncwarp();

    // Each warp reads only the shared-memory rows it wrote.
    if (col >= ow) return;
    const int64_t out_plane = int64_t(oh) * ow;
    float* dst = out + int64_t(n) * 64 * out_plane + int64_t(y) * ow + col;
    const bool odd_valid = col + 1 < ow;

    #pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const int m = 16 * warp + i;
        float2 v = *reinterpret_cast<const float2*>(&sm.output[m][2 * lane]);
        if (!isfinite(v.x)) {
            v.x = native_dot<W256>(image_row, weight, m, col, h, width);
        }
        if (odd_valid && !isfinite(v.y)) {
            v.y = native_dot<W256>(image_row, weight, m, col + 1, h, width);
        }

        float* p = dst + m * out_plane;
        if constexpr (W256) {
            // With OW=254, the last pair is either fully live or fully masked.
            *reinterpret_cast<float2*>(p) = v;
        } else {
            p[0] = v.x;
            if (odd_valid) p[1] = v.y;
        }
    }
#endif
}

struct ConvParams {
    int64_t ci, co, ih, iw, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    int64_t ci_group, co_group;
};

__global__ void conv_direct_fp32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    ConvParams p,
    int64_t elements) {
    const int64_t iplane = p.ih * p.iw;
    const int64_t oplane = p.oh * p.ow;

    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements;
         index += int64_t(gridDim.x) * blockDim.x) {
        const int64_t nc = index / oplane;
        const int64_t s = index - nc * oplane;
        const int64_t n = nc / p.co;
        const int64_t m = nc - n * p.co;
        const int64_t oy = s / p.ow;
        const int64_t ox = s - oy * p.ow;
        const int64_t iy0 = oy * p.sy - p.py;
        const int64_t ix0 = ox * p.sx - p.px;
        const int64_t c0 = (m / p.co_group) * p.ci_group;
        const float* src = x + (n * p.ci + c0) * iplane;
        const float* f = weight + m * p.ci_group * p.kh * p.kw;

        float sum = 0.0f;
        for (int64_t c = 0; c < p.ci_group; ++c) {
            for (int64_t ry = 0; ry < p.kh; ++ry) {
                const int64_t iy = iy0 + ry * p.dy;
                for (int64_t rx = 0; rx < p.kw; ++rx) {
                    const int64_t ix = ix0 + rx * p.dx;
                    const float v = (iy >= 0 && iy < p.ih && ix >= 0 && ix < p.iw)
                        ? src[c * iplane + iy * p.iw + ix] : 0.0f;
                    sum = __fmaf_rn(*f++, v, sum);
                }
            }
        }
        out[index] = sum;
    }
}

} // namespace

at::Tensor implicit_conv_fp32(
    const at::Tensor& x, const at::Tensor& weight,
    int64_t sy, int64_t sx, int64_t py, int64_t px,
    int64_t dy, int64_t dx, int64_t groups) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device(),
                "expected input and weight on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4, "expected NCHW and OIHW");
    TORCH_CHECK(sy > 0 && sx > 0 && py >= 0 && px >= 0 && dy > 0 && dx > 0,
                "invalid convolution stride, padding, or dilation");

    const int64_t n = x.size(0), ci = x.size(1), co = weight.size(0);
    const int64_t h = x.size(2), w = x.size(3);
    const int64_t kh = weight.size(2), kw = weight.size(3);
    TORCH_CHECK(groups > 0 && ci > 0 && co > 0 &&
                ci % groups == 0 && co % groups == 0 &&
                weight.size(1) == ci / groups,
                "invalid convolution channels or groups");
    TORCH_CHECK(h > 0 && w > 0 && kh > 0 && kw > 0,
                "invalid spatial or filter size");
    const int64_t nh = h + 2 * py - (kh - 1) * dy - 1;
    const int64_t nw = w + 2 * px - (kw - 1) * dx - 1;
    TORCH_CHECK(nh >= 0 && nw >= 0, "kernel exceeds padded input size");
    const int64_t oh = nh / sy + 1;
    const int64_t ow = nw / sx + 1;

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({n, co, oh, ow}, x.options());
    if (out.numel() == 0) return out;

    const auto input = x.contiguous();
    const auto filter = weight.contiguous();
    const float* xp = input.data_ptr<float>();
    const float* fp = filter.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());

    const bool specialized =
        ci == 16 && co == 64 && kh == 3 && kw == 3 &&
        sy == 1 && sx == 1 && py == 0 && px == 0 &&
        dy == 1 && dx == 1 && groups == 1 &&
        n <= 65535 && oh <= 65535 && w <= 2147483584LL &&
        (reinterpret_cast<std::uintptr_t>(fp) & 15) == 0 &&
        at::cuda::getDeviceProperties(x.get_device())->major >= 8;

    if (specialized) {
        const dim3 grid(
            static_cast<unsigned>((ow + kSpatial - 1) / kSpatial),
            static_cast<unsigned>(oh), static_cast<unsigned>(n));
        if (w == 256 && (reinterpret_cast<std::uintptr_t>(xp) & 7) == 0) {
            conv_wmma<true><<<grid, kConvThreads, 0, stream.stream()>>>(
                xp, fp, op, static_cast<int>(h), 256);
        } else {
            conv_wmma<false><<<grid, kConvThreads, 0, stream.stream()>>>(
                xp, fp, op, static_cast<int>(h), static_cast<int>(w));
        }
    } else {
        const ConvParams p{
            ci, co, h, w, oh, ow, kh, kw, sy, sx, py, px, dy, dx,
            ci / groups, co / groups
        };
        constexpr int threads = 128;
        const int blocks = static_cast<int>(
            std::min<int64_t>((out.numel() - 1) / threads + 1, 65535));
        conv_direct_fp32<<<blocks, threads, 0, stream.stream()>>>(
            xp, fp, op, p, out.numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Existing bias / reduction / activation implementation.
constexpr int kThreads = 128;

template <bool Save>
__device__ __forceinline__ void update_min(
    float value, int channel, float& best, int& winner) {
    // Strict comparison retains the first tie, including signed zeros.
    // An unordered comparison selects the first NaN and then keeps it.
    const bool take = !(value >= best) && !isnan(best);
    best = take ? value : best;
    if constexpr (Save) {
        winner = take ? channel : winner;
    }
}

template <bool Save, int StaticChannels>
__global__ __launch_bounds__(kThreads)
void reduce_vec4(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    int channels,
    int64_t plane) {
    const int64_t s = 4 * (int64_t(blockIdx.x) * kThreads + threadIdx.x);
    if (s >= plane) return;

    const int64_t dst = int64_t(blockIdx.y) * plane + s;
    const float* row = x + int64_t(blockIdx.y) * channels * plane + s;
    const int count = StaticChannels == 0 ? channels : StaticChannels;

    float4 m = make_float4(
        CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F);
    int4 w = make_int4(0, 0, 0, 0);

    #pragma unroll 4
    for (int c = 0; c < count; ++c) {
        const float4 v =
            *reinterpret_cast<const float4*>(row + int64_t(c) * plane);
        const float b = bias[c];
        update_min<Save>(__fadd_rn(v.x, b), c, m.x, w.x);
        update_min<Save>(__fadd_rn(v.y, b), c, m.y, w.y);
        update_min<Save>(__fadd_rn(v.z, b), c, m.z, w.z);
        update_min<Save>(__fadd_rn(v.w, b), c, m.w, w.w);
    }

    const float4 t = make_float4(
        tanhf(m.x), tanhf(m.y), tanhf(m.z), tanhf(m.w));
    *reinterpret_cast<float4*>(out + dst) = make_float4(
        tanhf(t.x), tanhf(t.y), tanhf(t.z), tanhf(t.w));

    if constexpr (Save) {
        *reinterpret_cast<float4*>(first + dst) = t;
        *reinterpret_cast<int4*>(winners + dst) = w;
    }
}

template <bool Save>
__global__ __launch_bounds__(kThreads)
void reduce_strided(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    int channels,
    int64_t plane,
    int64_t width,
    int64_t sn, int64_t sc, int64_t sh, int64_t sw) {
    const int64_t s = int64_t(blockIdx.x) * kThreads + threadIdx.x;
    if (s >= plane) return;

    const int64_t n = blockIdx.y;
    const int64_t h = s / width;
    const int64_t col = s - h * width;
    const float* row = x + n * sn + h * sh + col * sw;

    float best = CUDART_INF_F;
    int winner = 0;
    #pragma unroll 4
    for (int c = 0; c < channels; ++c) {
        update_min<Save>(
            __fadd_rn(row[int64_t(c) * sc], bias[c]), c, best, winner);
    }

    const int64_t dst = n * plane + s;
    const float t = tanhf(best);
    out[dst] = tanhf(t);
    if constexpr (Save) {
        first[dst] = t;
        winners[dst] = winner;
    }
}

template <bool Save>
void launch_reduce(
    const at::Tensor& x,
    const at::Tensor& bias,
    at::Tensor& out,
    at::Tensor& first,
    at::Tensor& winners,
    cudaStream_t stream) {
    const int channels = static_cast<int>(x.size(1));
    const int64_t plane = x.size(2) * x.size(3);
    const float* xp = x.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    float* tp = Save ? first.data_ptr<float>() : nullptr;
    int* wp = Save ? winners.data_ptr<int>() : nullptr;

    const bool vectorized =
        x.is_contiguous() && plane % 4 == 0 &&
        (reinterpret_cast<std::uintptr_t>(xp) & 15) == 0;

    const int tile = vectorized ? 4 * kThreads : kThreads;
    const dim3 grid(
        static_cast<unsigned>((plane + tile - 1) / tile),
        static_cast<unsigned>(x.size(0)));

    if (vectorized) {
        if (channels == 64) {
            reduce_vec4<Save, 64><<<grid, kThreads, 0, stream>>>(
                xp, bp, op, tp, wp, channels, plane);
        } else {
            reduce_vec4<Save, 0><<<grid, kThreads, 0, stream>>>(
                xp, bp, op, tp, wp, channels, plane);
        }
    } else {
        reduce_strided<Save><<<grid, kThreads, 0, stream>>>(
            xp, bp, op, tp, wp, channels, plane, x.size(3),
            x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<at::Tensor> bias_min_tanh_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save) {
    TORCH_CHECK(x.is_cuda() && bias.device() == x.device(),
                "expected convolution output and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "expected FP32 convolution output and bias");
    TORCH_CHECK(x.dim() == 4 && x.size(1) > 0 &&
                bias.dim() == 1 && bias.size(0) == x.size(1),
                "expected NCHW input and one bias per channel");
    TORCH_CHECK(x.size(0) <= 65535, "batch exceeds the CUDA grid y limit");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {x.size(0), int64_t(1), x.size(2), x.size(3)};
    auto out = at::empty(shape, x.options());
    at::Tensor first, winners;
    if (save) {
        first = at::empty(shape, x.options());
        winners = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        const auto bias_contiguous = bias.contiguous();
        if (save) {
            launch_reduce<true>(x, bias_contiguous, out, first, winners, stream.stream());
        } else {
            launch_reduce<false>(x, bias_contiguous, out, first, winners, stream.stream());
        }
    }

    if (save) return {out, first, winners};
    return {out};
}
"""

_ext = load_inline(
    name="implicit_wmma_conv_bias_min_tanh_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["implicit_conv_fp32", "bias_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _conv_forward(x, weight, stride, padding, dilation, groups):
    return _ext.implicit_conv_fp32(
        x, weight, *stride, *padding, *dilation, groups
    )


class _ImplicitConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, stride, padding, dilation, groups):
        ctx.save_for_backward(x, weight)
        ctx.params = stride, padding, dilation, groups
        return _conv_forward(x, weight, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.params
        need_x, need_weight = ctx.needs_input_grad[:2]
        dx, dw, _ = torch.ops.aten.convolution_backward.default(
            grad_output, x, weight, None,
            stride, padding, dilation, False, (0, 0), groups,
            (need_x, need_weight, False),
        )
        return dx, dw, None, None, None, None


class _BiasMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        out, first, winners = _ext.bias_min_tanh_cuda(x, bias, True)
        ctx.save_for_backward(out, first, winners)
        ctx.conv_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        out, first, winners = ctx.saved_tensors
        grad = torch.ops.aten.tanh_backward.default(grad_out, out)
        grad = torch.ops.aten.tanh_backward.default(grad, first)

        grad_conv = grad.new_zeros(ctx.conv_shape)
        grad_conv.scatter_(1, winners.to(torch.int64), grad)
        grad_bias = (
            grad_conv.sum(dim=(0, 2, 3)) if ctx.needs_input_grad[1] else None
        )
        return grad_conv if ctx.needs_input_grad[0] else None, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        padding = conv.padding
        if isinstance(padding, str):
            if padding == "same":
                ph = (conv.kernel_size[0] - 1) * conv.dilation[0]
                pw = (conv.kernel_size[1] - 1) * conv.dilation[1]
                if (ph | pw) & 1:
                    x = F.pad(x, (pw // 2, (pw + 1) // 2,
                                  ph // 2, (ph + 1) // 2))
                    padding = (0, 0)
                else:
                    padding = (ph // 2, pw // 2)
            elif padding == "valid":
                padding = (0, 0)
            else:
                raise ValueError(f"Unsupported padding: {padding!r}")

        params = (conv.stride, padding, conv.dilation, conv.groups)
        grad_enabled = torch.is_grad_enabled()
        if grad_enabled and (x.requires_grad or conv.weight.requires_grad):
            y = _ImplicitConv.apply(x, conv.weight, *params)
        else:
            y = _conv_forward(x, conv.weight, *params)

        if grad_enabled and (y.requires_grad or conv.bias.requires_grad):
            return _BiasMinTanh.apply(y, conv.bias)
        return _ext.bias_min_tanh_cuda(y, conv.bias, False)[0]


if __name__ == "__main__":
    # Reference calculations and timing are not part of the model's dispatch.
    torch.manual_seed(0)
    torch.backends.cudnn.conv.fp32_precision = "ieee"

    def reference_conv(model, x):
        c = model.conv
        return F.conv2d(x, c.weight, None, c.stride, c.padding,
                        c.dilation, c.groups)

    def original(model, x):
        y = reference_conv(model, x)
        return (y + model.conv.bias[None, :, None, None]).min(
            dim=1, keepdim=True
        ).values.tanh().tanh()

    def custom_conv(model, x):
        c = model.conv
        return _conv_forward(x, c.weight, c.stride, c.padding,
                             c.dilation, c.groups)

    def check_gradients():
        model = ModelNew(16, 64, 3).cuda()
        x = torch.rand(2, 16, 7, 256, device="cuda", requires_grad=True)
        inputs = (x, model.conv.weight, model.conv.bias)

        with torch.no_grad():
            model.conv.weight.mul_(0.1)
            model.conv.bias.fill_(0.6)
            model.conv.bias[0] = -0.35

        for exact_tie in (False, True):
            if exact_tie:
                with torch.no_grad():
                    model.conv.weight[1].copy_(model.conv.weight[0])
                    model.conv.bias[1].copy_(model.conv.bias[0])

            actual, expected = model(x), original(model, x)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            upstream = torch.randn_like(actual) * 0.01
            actual_grads = torch.autograd.grad(actual, inputs, upstream)
            expected_grads = torch.autograd.grad(expected, inputs, upstream)
            for got, want in zip(actual_grads, expected_grads):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-6)
            if exact_tie:
                assert actual_grads[1][1].count_nonzero().item() == 0
                assert actual_grads[2][1].item() == 0

    def time_cuda(fn, warmup=8, iterations=30):
        for _ in range(warmup):
            result = fn()
            del result
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            result = fn()
            del result
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) / iterations

    check_gradients()
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    with torch.inference_mode():
        actual = model(x)
        expected = original(model, x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(
            actual[..., 192:], expected[..., 192:], rtol=1e-5, atol=2e-6
        )
        del actual, expected

        # Exercise the generic grouped/strided/padded/dilated kernel too.
        generic = ModelNew(4, 6, (2, 3)).cuda().eval()
        generic.conv = nn.Conv2d(
            4, 6, (2, 3), stride=(2, 1), padding=(1, 2),
            dilation=(1, 2), groups=2, device="cuda"
        )
        gx = torch.rand(2, 4, 11, 13, device="cuda")
        torch.testing.assert_close(
            generic(gx), original(generic, gx), rtol=1e-5, atol=2e-6
        )

        for label, fn in (
            ("original forward", lambda: original(model, x)),
            ("WMMA forward", lambda: model(x)),
            ("original convolution only", lambda: reference_conv(model, x)),
            ("WMMA convolution only", lambda: custom_conv(model, x)),
        ):
            print(f"{label}: {time_cuda(fn):.3f} ms")
