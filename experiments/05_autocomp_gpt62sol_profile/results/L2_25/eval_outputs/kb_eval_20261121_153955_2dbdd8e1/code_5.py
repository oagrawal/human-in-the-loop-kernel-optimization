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
constexpr int kTileX = 64;
constexpr int kKTiles = 18;
constexpr int kNTiles = 8;
constexpr int kPacked = kKTiles * kNTiles * 32;
constexpr int kPitch = 72;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct Pick {
    float value;
    int channel;
};

// Each lane visits its channels in ascending order.
__device__ __forceinline__ Pick update_pick(Pick p, float value, int channel) {
    return (!(value >= p.value) && !isnan(p.value))
        ? Pick{value, channel} : p;
}

// Between lanes, use the channel index to break ties, including NaN ties.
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
        const float* image = x + (int64_t(n) * g.ci + cbase + ic) * g.ih * g.iw;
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

// Direct FP32 convolution for geometries not covered by the Tensor Core tile.
// It still fuses the reduction and activations and never writes an NCHW result.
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
            const float v = __fadd_rn(conv_one(x, w, g, n, oy, ox, int(oc)), bias[oc]);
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

// Store the two high and two residual B registers for each MMA lane.
__global__ void pack_filters(const float* __restrict__ w, uint4* __restrict__ packed) {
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

__device__ __forceinline__ void mma(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Splitting a non-finite operand can introduce a NaN (e.g. Inf - Inf).
// Recompute only the affected output site using direct FP32 arithmetic.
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
    constexpr int kHalf = kNTiles / 2;
    __shared__ unsigned sh_hi[48 * kPitch];
    __shared__ unsigned sh_lo[48 * kPitch];
    __shared__ float partial_value[2][kTileX];
    __shared__ int partial_channel[2][kTileX];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int n = blockIdx.z;
    const int oy = blockIdx.y;
    const int bx = kTileX * blockIdx.x;

    // Stage three rows per input channel, including the two-column halo.
    for (int line = warp; line < 48; line += kWarps) {
        const int r = line >> 4;
        const int ic = line & 15;
        const float* row =
            x + ((int64_t(n) * 16 + ic) * g.ih + oy + r) * g.iw;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col = lane + 32 * j;
            if (col < kTileX + 2) {
                const float v = bx + col < g.iw ? row[bx + col] : 0.0f;
                const unsigned h = to_tf32(v);
                sh_hi[line * kPitch + col] = h;
                sh_lo[line * kPitch + col] = residual(v, h);
            }
        }
    }
    __syncthreads();

    // Warps 0/1 share positions 0-31; warps 2/3 share positions 32-63.
    // The two warps in each pair own disjoint halves of the channels.
    const int half = warp & 1;
    const int j0 = half * kHalf;
    const int p0 = 32 * (warp >> 1) + quad;
    float main[2][kHalf][4] = {};
    float corr[2][kHalf][4] = {};

    #pragma unroll 1
    for (int k = 0; k < kKTiles; ++k) {
        const int tap = k >> 1;
        const int r = tap / 3;
        const int s = tap - 3 * r;
        const int ic = (k & 1) * 8 + sub;
        const int a = (r * 16 + ic) * kPitch + p0 + s;

        unsigned hi[2][4], lo[2][4];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int i = a + 16 * t;
            hi[t][0] = sh_hi[i];
            hi[t][1] = sh_hi[i + 8];
            hi[t][2] = sh_hi[i + 4 * kPitch];
            hi[t][3] = sh_hi[i + 4 * kPitch + 8];
            lo[t][0] = sh_lo[i];
            lo[t][1] = sh_lo[i + 8];
            lo[t][2] = sh_lo[i + 4 * kPitch];
            lo[t][3] = sh_lo[i + 4 * kPitch + 8];
        }

        #pragma unroll
        for (int j = 0; j < kHalf; ++j) {
            const uint4 b = __ldg(packed + (k * kNTiles + j0 + j) * 32 + lane);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const auto& h = hi[t];
                const auto& l = lo[t];
                mma(main[t][j], h[0], h[1], h[2], h[3], b.x, b.y);
                mma(corr[t][j], h[0], h[1], h[2], h[3], b.z, b.w);
                mma(corr[t][j], l[0], l[1], l[2], l[3], b.x, b.y);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        Pick p{CUDART_INF_F, j0 * 8 + sub * 2};
        Pick q = p;
        #pragma unroll
        for (int j = 0; j < kHalf; ++j) {
            const int c = (j0 + j) * 8 + sub * 2;
            const float b0 = bias[c];
            const float b1 = bias[c + 1];
            const auto& m = main[t][j];
            const auto& e = corr[t][j];
            p = update_pick(p, __fadd_rn(__fadd_rn(m[0], e[0]), b0), c);
            p = update_pick(p, __fadd_rn(__fadd_rn(m[1], e[1]), b1), c + 1);
            q = update_pick(q, __fadd_rn(__fadd_rn(m[2], e[2]), b0), c);
            q = update_pick(q, __fadd_rn(__fadd_rn(m[3], e[3]), b1), c + 1);
        }
        p = warp_min<4>(p);
        q = warp_min<4>(q);
        if (sub == 0) {
            const int pos = p0 + 16 * t;
            partial_value[half][pos] = p.value;
            partial_channel[half][pos] = p.channel;
            partial_value[half][pos + 8] = q.value;
            partial_channel[half][pos + 8] = q.channel;
        }
    }
    __syncthreads();

    const int ox = bx + tid;
    if (tid < kTileX && ox < g.ow) {
        Pick p = merge_pick(
            Pick{partial_value[0][tid], partial_channel[0][tid]},
            Pick{partial_value[1][tid], partial_channel[1][tid]});
        if (!isfinite(p.value)) {
            p = recompute_site(x, weight, bias, g, n, oy, ox);
        }
        const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
        store_result<Save>(p, i, out, first, winners);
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
        // Pack on the current stream, so the launch always sees current weights.
        auto storage = at::empty({kPacked, 4}, x.options().dtype(at::kInt));
        auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
        pack_filters<<<(kPacked + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            wp, packed);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const dim3 grid((g.ow + kTileX - 1) / kTileX, g.oh, g.n);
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

} // namespace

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


_ext = load_inline(
    name="fused_a100_conv_min_tanh_tf32x3",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_conv_min_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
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
    # A100 timing, saved-winner parity against the original, and compiler
    # register/spill counts have not been verified here.
    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    with torch.inference_mode():
        # Compare against full FP32 rather than a plain-TF32 cuDNN reference.
        # Near ties may select a different winner than the cuDNN reference.
        with torch.backends.cudnn.flags(allow_tf32=False):
            expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected

        for _ in range(8):
            model(x)
        torch.cuda.synchronize()

        # Time the entire forward, including pack_filters on every iteration.
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        iterations = 30
        start.record()
        for _ in range(iterations):
            model(x)
        stop.record()
        stop.synchronize()
        print(f"fused: {start.elapsed_time(stop) / iterations:.3f} ms/forward")
