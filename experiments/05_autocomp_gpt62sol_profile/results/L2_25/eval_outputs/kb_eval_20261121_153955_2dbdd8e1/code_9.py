import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <cstdint>
#include <vector>

std::vector<at::Tensor> conv_min_tanh_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save);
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

constexpr int Threads = 256;
constexpr int Positions = 128;
constexpr int KStep = 16;

struct Output {
    float* result;
    float* first;
    int* winner;
};

struct Min {
    float value;
    int channel;
};

// The candidate comes from a later channel. Keep the first tie and the
// first NaN, including when merging two contiguous channel ranges.
__device__ __forceinline__ void append_min(Min& a, float b, int channel) {
    const bool take = !(b >= a.value) && a.value == a.value;
    a.value = take ? b : a.value;
    a.channel = take ? channel : a.channel;
}

// The candidates need not be in channel order in the register epilogue.
__device__ __forceinline__ Min merge_unordered(Min a, Min b) {
    const bool an = a.value != a.value;
    const bool bn = b.value != b.value;
    const bool earlier = b.channel < a.channel;
    const bool take = bn ? (!an || earlier)
                         : (!an && (b.value < a.value ||
                                    (b.value == a.value && earlier)));
    return {take ? b.value : a.value, take ? b.channel : a.channel};
}

template <bool Save>
__device__ __forceinline__ void write_result(Output out, int64_t i, Min a) {
    const float t = tanhf(a.value);
    out.result[i] = tanhf(t);
    if constexpr (Save) {
        out.first[i] = t;
        out.winner[i] = a.channel;
    }
}

__device__ __forceinline__ int paired_position() {
    return (threadIdx.x >> 5) * 16 + (threadIdx.x & 15);
}

template <bool Save>
__device__ __forceinline__ void finish_pair(
    Min a, bool valid, int64_t i, Output out) {
    const float other = __shfl_xor_sync(0xffffffffu, a.value, 16);
    int channel = 0;
    if constexpr (Save)
        channel = __shfl_xor_sync(0xffffffffu, a.channel, 16);
    if (valid && !(threadIdx.x & 16)) {
        append_min(a, other, channel);
        write_result<Save>(out, i, a);
    }
}

__device__ __forceinline__ unsigned tf32_bits(float x) {
    unsigned v;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(v) : "f"(x));
    return v;
}

__device__ __forceinline__ bool needs_scalar(float x) {
    // Includes NaNs, infinities and operands too large for safe splitting
    // and accumulation in the Tensor Core path.
    return (__float_as_uint(x) & 0x7fffffffu) > 0x5d800000u;
}

struct U4 { unsigned x0, x1, x2, x3; };
struct U2 { unsigned x0, x1; };
struct Acc { float x0, x1, x2, x3; };

__device__ __forceinline__ void mma(Acc& d, U4 a, U2 b) {
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x0), "+f"(d.x1), "+f"(d.x2), "+f"(d.x3)
        : "r"(a.x0), "r"(a.x1), "r"(a.x2), "r"(a.x3),
          "r"(b.x0), "r"(b.x1));
}

// Six source rows cover all 16 K coefficients, regardless of k0 % 3.
// Each row holds 128 columns and two halo pixels. The 144-word pitch
// shifts successive rows by 16 banks; identical pixel reads broadcast.
using ImageTile = unsigned[6][144];
using WeightTile = unsigned[64][20];

struct AFragments {
    U4 first, second;
};

__device__ __forceinline__ AFragments load_a(
    const ImageTile& a, int row0, int col0, int row1, int col1) {
    const unsigned* p0 = &a[row0][col0];
    const unsigned* p1 = &a[row1][col1];
    return {
        {p0[0],  p0[8],  p1[0],  p1[8]},
        {p0[16], p0[24], p1[16], p1[24]}
    };
}

__device__ __forceinline__ U2 load_b(const WeightTile& b, int n, int k) {
    return {b[n][k], b[n][k + 4]};
}

__device__ __forceinline__ int image_row_offset(int g) {
    const int c = g / 3;
    return c * 65536 + (g - 3 * c) * 256;
}

__device__ __forceinline__ void stage_pixel(
    float v, unsigned& hi, unsigned& lo) {
    const unsigned h = tf32_bits(v);
    hi = h;
    lo = tf32_bits(__fsub_rn(v, __uint_as_float(h)));
}

union SharedTile {
    struct {
        ImageTile a_hi, a_lo;
        WeightTile b_hi, b_lo;
    } operands;
    Min partial[2][Positions];
};

__device__ __noinline__ float scalar_3x3(
    const float* x, const float* w) {
    float v = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int s = 0; s < 3; ++s)
                v = __fmaf_rn(x[c * 65536 + r * 256 + s],
                              w[c * 9 + r * 3 + s], v);
        }
    }
    return v;
}

__device__ __forceinline__ Min reduce_four(Min a) {
    #pragma unroll
    for (int delta = 1; delta <= 2; delta *= 2) {
        const Min b{
            __shfl_xor_sync(0xffffffffu, a.value, delta),
            __shfl_xor_sync(0xffffffffu, a.channel, delta)
        };
        a = merge_unordered(a, b);
    }
    return a;
}

template <bool Save>
__global__ __launch_bounds__(Threads, 2) void conv3x3_min_16x64(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ bias, Output out) {
    __shared__ SharedTile tile;
    __shared__ float sbias[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int row_lane = (tid & 31) >> 2;
    const int k_lane = tid & 3;
    const int pos0 = (warp & 3) * 32;
    const int ch0 = (warp >> 2) * 32;
    const int col0 = blockIdx.x * Positions;
    const bool right = blockIdx.x != 0;
    const int valid_positions = right ? Positions - 2 : Positions;
    const int pixel = tid & (Positions - 1);
    const int strip_lane = tid >> 7;
    const int row = blockIdx.y;
    const int64_t n = blockIdx.z;
    const int64_t dst = (n * 254 + row) * 254 + col0;
    const float* xbase = x + n * (16 * 65536) + row * 256 + col0;

    if (tid < 64)
        sbias[tid] = bias[tid];

    // Each warp owns 32 positions by 32 channels. Accumulate the main
    // product and the two residual products separately in FP32.
    Acc hi[2][4] = {};
    Acc correction[2][4] = {};

    #pragma unroll 1
    for (int k0 = 0; k0 < 144; k0 += KStep) {
        bool exceptional = false;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = tid + j * Threads;
            const int c = e / KStep, k = e % KStep;
            const float v = weight[c * 144 + k0 + k];
            const unsigned h = tf32_bits(v);
            tile.operands.b_hi[c][k] = h;
            tile.operands.b_lo[c][k] = tf32_bits(__fsub_rn(v, __uint_as_float(h)));
            exceptional |= needs_scalar(v);
        }

        const int first_row = k0 / 3;
        const int phase = k0 - 3 * first_row;

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int strip = strip_lane + 2 * j;
            const float v = xbase[image_row_offset(first_row + strip) + pixel];
            stage_pixel(v, tile.operands.a_hi[strip][pixel],
                           tile.operands.a_lo[strip][pixel]);

            // Match the old exceptional vote exactly: the first strip
            // starts at offset phase, and the last strip ends at phase.
            // Pixels used only by invalid output positions must not vote.
            const bool used =
                (j != 0 || strip_lane != 0 || pixel >= phase) &&
                (j != 2 || strip_lane == 0 || pixel < valid_positions + phase);
            exceptional |= needs_scalar(v) & used;
        }

        if (tid < 12) {
            const int strip = tid >> 1;
            const int halo = tid & 1;
            const int pixel_halo = Positions + halo;
            const float v = right ? 0.0f
                : xbase[image_row_offset(first_row + strip) + pixel_halo];
            stage_pixel(v, tile.operands.a_hi[strip][pixel_halo],
                           tile.operands.a_lo[strip][pixel_halo]);
            exceptional |= needs_scalar(v) & (strip != 5 || halo < phase);
        }

        // Also publishes the operands and bias. An exceptional tile is
        // recomputed with FP32 FMAs, without invoking PyTorch convolution.
        if (__syncthreads_or(exceptional)) {
            const int s = paired_position();
            const bool valid = col0 + s < 254;
            const int lo = (tid & 16) ? 32 : 0;
            Min best{CUDART_INF_F, lo};
            if (valid) {
                #pragma unroll 1
                for (int c = lo; c < lo + 32; ++c) {
                    const float v = scalar_3x3(xbase + s, weight + c * 144);
                    append_min(best, __fadd_rn(v, sbias[c]), c);
                }
            }
            finish_pair<Save>(best, valid, dst + s, out);
            return;
        }

        #pragma unroll
        for (int half = 0; half < KStep; half += 8) {
            const int k = half + k_lane;
            const int m = pos0 + row_lane;
            const int q0 = phase + k;
            const int q1 = q0 + 4;
            const int r0 = q0 / 3;
            const int r1 = q1 / 3;
            const int c0 = m + q0 - 3 * r0;
            const int c1 = m + q1 - 3 * r1;
            const AFragments ah = load_a(tile.operands.a_hi, r0, c0, r1, c1);
            const AFragments al = load_a(tile.operands.a_lo, r0, c0, r1, c1);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = ch0 + j * 8 + row_lane;
                const U2 bh = load_b(tile.operands.b_hi, c, k);
                const U2 bl = load_b(tile.operands.b_lo, c, k);
                mma(hi[0][j], ah.first, bh);
                mma(hi[1][j], ah.second, bh);
                mma(correction[0][j], ah.first, bl);
                mma(correction[1][j], ah.second, bl);
                mma(correction[0][j], al.first, bh);
                mma(correction[1][j], al.second, bh);
            }
        }
        __syncthreads();
    }

    // Reduce the MMA fragments in registers. Shared memory holds only
    // two partial minima per position, not the full convolution tile.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        Min best0{CUDART_INF_F, ch0 + 2 * k_lane};
        Min best1 = best0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = ch0 + j * 8 + 2 * k_lane;
            const Acc h = hi[i][j], l = correction[i][j];
            const float b0 = sbias[c], b1 = sbias[c + 1];
            append_min(best0, __fadd_rn(__fadd_rn(h.x0, l.x0), b0), c);
            append_min(best0, __fadd_rn(__fadd_rn(h.x1, l.x1), b1), c + 1);
            append_min(best1, __fadd_rn(__fadd_rn(h.x2, l.x2), b0), c);
            append_min(best1, __fadd_rn(__fadd_rn(h.x3, l.x3), b1), c + 1);
        }
        best0 = reduce_four(best0);
        best1 = reduce_four(best1);
        if (k_lane == 0) {
            const int s = pos0 + 16 * i + row_lane;
            tile.partial[warp >> 2][s] = best0;
            tile.partial[warp >> 2][s + 8] = best1;
        }
    }
    __syncthreads();

    if (tid < Positions && col0 + tid < 254) {
        Min a = tile.partial[0][tid];
        const Min b = tile.partial[1][tid];
        append_min(a, b.value, b.channel);
        write_result<Save>(out, dst + tid, a);
    }
}

struct Geometry {
    int64_t ci, hi, wi, co, oh, ow;
    int64_t kh, kw, sh, sw, ph, pw, dh, dw;
    int64_t filter_ci, groups, positions;
};

template <bool Save>
__global__ void conv_min_tanh_general(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ bias, Geometry p, Output out) {
    const int64_t plane = p.oh * p.ow;
    const int64_t out_per_group = p.co / p.groups;
    const int64_t filter_size = p.filter_ci * p.kh * p.kw;
    const int split = static_cast<int>((p.co + 1) / 2);
    const bool upper = (threadIdx.x & 16) != 0;
    const int lo = upper ? split : 0;
    const int hi = upper ? static_cast<int>(p.co) : split;

    for (int64_t base = int64_t(blockIdx.x) * Positions;
         base < p.positions; base += int64_t(gridDim.x) * Positions) {
        const int64_t dst = base + paired_position();
        const bool valid = dst < p.positions;
        Min best{CUDART_INF_F, lo};

        if (valid) {
            const int64_t n = dst / plane;
            const int64_t s = dst - n * plane;
            const int64_t r0 = (s / p.ow) * p.sh - p.ph;
            const int64_t c0 = (s % p.ow) * p.sw - p.pw;
            for (int c = lo; c < hi; ++c) {
                const int64_t ic0 = (c / out_per_group) * p.filter_ci;
                const float* image = x + (n * p.ci + ic0) * p.hi * p.wi;
                const float* filter = weight + int64_t(c) * filter_size;
                float v = 0.0f;
                for (int64_t ic = 0; ic < p.filter_ci; ++ic) {
                    for (int64_t kh = 0; kh < p.kh; ++kh) {
                        const int64_t r = r0 + kh * p.dh;
                        if (r < 0 || r >= p.hi)
                            continue;
                        for (int64_t kw = 0; kw < p.kw; ++kw) {
                            const int64_t col = c0 + kw * p.dw;
                            if (col >= 0 && col < p.wi)
                                v = __fmaf_rn(image[(ic * p.hi + r) * p.wi + col],
                                              filter[(ic * p.kh + kh) * p.kw + kw], v);
                        }
                    }
                }
                append_min(best, __fadd_rn(v, bias[c]), c);
            }
        }
        finish_pair<Save>(best, valid, dst, out);
    }
}

template <bool Save>
void launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b,
            const Geometry& p, Output out, cudaStream_t stream) {
    const bool specialized =
        p.ci == 16 && p.co == 64 && p.groups == 1 &&
        p.hi == 256 && p.wi == 256 && p.kh == 3 && p.kw == 3 &&
        p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 &&
        p.dh == 1 && p.dw == 1 && x.size(0) <= 65535;
    const float* xp = x.data_ptr<float>();
    const float* wp = w.data_ptr<float>();
    const float* bp = b.data_ptr<float>();

    if (specialized) {
        const dim3 grid(2, 254, static_cast<unsigned>(x.size(0)));
        conv3x3_min_16x64<Save><<<grid, Threads, 0, stream>>>(xp, wp, bp, out);
    } else {
        const unsigned blocks = static_cast<unsigned>(
            std::min<int64_t>(65535, (p.positions - 1) / Positions + 1));
        conv_min_tanh_general<Save><<<blocks, Threads, 0, stream>>>(
            xp, wp, bp, p, out);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<at::Tensor> conv_min_tanh_forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups, bool save) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device() &&
                x.device() == bias.device(), "expected tensors on one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and a 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2,
                "expected two spatial parameters");

    const auto n = x.size(0), ci = x.size(1), hi = x.size(2), wi = x.size(3);
    const auto co = weight.size(0), fc = weight.size(1);
    const auto kh = weight.size(2), kw = weight.size(3);
    TORCH_CHECK(groups > 0 && ci > 0 && ci % groups == 0 && fc == ci / groups &&
                co > 0 && co <= INT_MAX && co % groups == 0 && bias.size(0) == co,
                "invalid channels, bias, or groups");
    TORCH_CHECK(kh > 0 && kw > 0 && stride[0] > 0 && stride[1] > 0 &&
                dilation[0] > 0 && dilation[1] > 0 &&
                padding[0] >= 0 && padding[1] >= 0, "invalid convolution geometry");
    const int64_t hn = hi + 2 * padding[0] - dilation[0] * (kh - 1) - 1;
    const int64_t wn = wi + 2 * padding[1] - dilation[1] * (kw - 1) - 1;
    TORCH_CHECK(hn >= 0 && wn >= 0, "kernel exceeds padded input");
    const int64_t oh = hn / stride[0] + 1, ow = wn / stride[1] + 1;

    const c10::cuda::CUDAGuard guard(x.device());
    const auto shape = {n, int64_t(1), oh, ow};
    auto result = at::empty(shape, x.options());
    at::Tensor first, winner;
    if (save) {
        first = at::empty(shape, x.options());
        winner = at::empty(shape, x.options().dtype(at::kInt));
    }

    if (result.numel() != 0) {
        const auto xc = x.contiguous();
        const auto wc = weight.contiguous();
        const auto bc = bias.contiguous();
        const Geometry p{
            ci, hi, wi, co, oh, ow, kh, kw, stride[0], stride[1],
            padding[0], padding[1], dilation[0], dilation[1], fc, groups,
            result.numel()
        };
        const Output out{
            result.data_ptr<float>(),
            save ? first.data_ptr<float>() : nullptr,
            save ? winner.data_ptr<int>() : nullptr
        };
        const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        if (save)
            launch<true>(xc, wc, bc, p, out, stream.stream());
        else
            launch<false>(xc, wc, bc, p, out, stream.stream());
    }
    if (save)
        return {result, first, winner};
    return {result};
}
"""


_ext = load_inline(
    name="a100_register_conv_min_tanh_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["conv_min_tanh_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80"],
    verbose=False,
)


class _ConvMinTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        out, first, winner = _ext.conv_min_tanh_forward(
            x, weight, bias, stride, padding, dilation, groups, True
        )
        need_conv = any(ctx.needs_input_grad[:2])
        ctx.save_for_backward(
            out, first, winner, x if need_conv else None, weight if need_conv else None
        )
        ctx.geometry = stride, padding, dilation, groups
        ctx.channels = weight.size(0)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        out, first, winner, x, weight = ctx.saved_tensors
        need_x, need_weight, need_bias = ctx.needs_input_grad[:3]
        tanh_backward = torch.ops.aten.tanh_backward.default
        grad = tanh_backward(tanh_backward(grad_out, out), first)

        n, _, h, w = out.shape
        grad_conv = grad.new_zeros((n, ctx.channels, h, w))
        grad_conv.scatter_(1, winner.long(), grad)
        grad_bias = grad_conv.sum(dim=(0, 2, 3)) if need_bias else None

        grad_x = grad_weight = None
        if need_x or need_weight:
            stride, padding, dilation, groups = ctx.geometry
            grad_x, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_conv, x, weight, None, stride, padding, dilation,
                False, (0, 0), groups, (need_x, need_weight, False),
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
        return _ext.conv_min_tanh_forward(*args, False)[0]


if __name__ == "__main__":
    # Standalone validation and timing; nothing here runs on import.
    import sys

    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    def reference(z):
        c = model.conv
        y = torch.nn.functional.conv2d(
            z, c.weight, None, c.stride, c.padding, c.dilation, c.groups
        )
        return (y + c.bias.view(1, -1, 1, 1)).min(dim=1, keepdim=True).values.tanh().tanh()

    with torch.inference_mode():
        torch.testing.assert_close(model(x), reference(x), rtol=1e-5, atol=2e-6)

    z = x[:1].detach().requires_grad_()
    got, expected = model(z), reference(z)
    probe = torch.randn_like(got) / 64
    params = (z, model.conv.weight, model.conv.bias)
    got_grads = torch.autograd.grad(got, params, probe)
    expected_grads = torch.autograd.grad(expected, params, probe)
    for actual, target in zip(got_grads, expected_grads):
        torch.testing.assert_close(actual, target, rtol=2e-4, atol=4e-5)

    with torch.inference_mode():
        for label, forward in (("PyTorch reference", reference), ("Fused CUDA", model)):
            for _ in range(8):
                forward(x)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                forward(x)
            stop.record()
            stop.synchronize()
            print(f"{label}: {start.elapsed_time(stop) / 30:.3f} ms/forward")

        if "--profile" in sys.argv:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as profile:
                model(x)
                torch.cuda.synchronize()
            assert any("conv3x3_min_16x64" in e.name for e in profile.events())
