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
constexpr int kTileY = 4;
constexpr int kStageY = kTileY + 2;
constexpr int kStageX = kTileX + 2;
constexpr int kQuartets = 4;
constexpr int kQuartetSize = 4;
constexpr int kStageWords = kStageY * kQuartets * kStageX * kQuartetSize;
constexpr int kKTiles = 18;
constexpr int kNTiles = 8;
constexpr int kPacked = kKTiles * kNTiles * 32;

static_assert(kTileY == kWarps, "one output row per warp");
static_assert(kQuartets == kWarps, "one input channel quartet staged per warp");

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

// One aligned 16-byte row contains four whole TF32 words. The non-transposed
// b16 load puts two adjacent halves of the same word into each register.
__device__ __forceinline__ uint4 load_a_x4(const unsigned* row) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(row));
    uint4 a;
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory");
    return a;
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
    // [input row][channel quartet][x][channel within quartet].
    // Each x position is a 16-byte ldmatrix row. Total: 13.5 KiB per CTA.
    __shared__ __align__(16) unsigned sh_hi[kStageWords];
    __shared__ __align__(16) unsigned sh_lo[kStageWords];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int n = blockIdx.z;
    const int by = kTileY * blockIdx.y;
    const int bx = kTileX * blockIdx.x;

    // Eight lanes read consecutive x positions in each of four NCHW
    // channels. Their shared stores permute the 32 words of an x chunk.
    const int local_x = lane & 7;
    const int c = lane >> 3;
    const int ic = warp * kQuartetSize + c;
    const int64_t input_base =
        ((int64_t(n) * 16 + ic) * g.ih + by) * g.iw + bx;
    #pragma unroll 1
    for (int row = 0; row < kStageY; ++row) {
        const int64_t input_row = input_base + int64_t(row) * g.iw;
        const int stage_base = (row * kQuartets + warp) * kStageX * kQuartetSize;
        #pragma unroll
        for (int chunk = 0; chunk < 3; ++chunk) {
            const int tx = 8 * chunk + local_x;
            if (tx < kStageX) {
                float v = 0.0f;
                if (by + row < g.ih && bx + tx < g.iw) {
                    v = x[input_row + tx];
                }
                const unsigned h = to_tf32(v);
                const int offset = stage_base + tx * kQuartetSize + c;
                sh_hi[offset] = h;
                sh_lo[offset] = residual(v, h);
            }
        }
    }
    __syncthreads();

    // Every warp participates in staging. Only full warps enter the MMA loop.
    const int oy = by + warp;
    if (oy >= g.oh) return;

    float main[kNTiles][4] = {};
    float corr[kNTiles][4] = {};
    const int p0 = quad;
    const int m = lane >> 3;  // Each group of eight lanes supplies one matrix's rows.

    #pragma unroll 1
    for (int k = 0; k < kKTiles; ++k) {
        const int tap = k >> 1;
        const int r = tap / 3;
        const int s = tap - 3 * r;
        const int ax = local_x + 8 * (m & 1) + s;
        const int quartet = 2 * (k & 1) + (m >> 1);
        const int a = (((warp + r) * kQuartets + quartet) * kStageX + ax)
            * kQuartetSize;

        // Register order: (lower x, lower K), (upper x, lower K),
        //                 (lower x, upper K), (upper x, upper K).
        const uint4 h = load_a_x4(sh_hi + a);
        const uint4 l = load_a_x4(sh_lo + a);

        #pragma unroll
        for (int j = 0; j < kNTiles; ++j) {
            const uint4 b = __ldg(packed + (k * kNTiles + j) * 32 + lane);
            mma(main[j], h.x, h.y, h.z, h.w, b.x, b.y);
            mma(corr[j], h.x, h.y, h.z, h.w, b.z, b.w);
            mma(corr[j], l.x, l.y, l.z, l.w, b.x, b.y);
        }
    }

    // Each group of four lanes owns two spatial positions.
    Pick p{CUDART_INF_F, sub * 2};
    Pick q{CUDART_INF_F, sub * 2};
    #pragma unroll
    for (int j = 0; j < kNTiles; ++j) {
        const int c = j * 8 + sub * 2;
        const float b0 = bias[c];
        const float b1 = bias[c + 1];
        p = update_pick(p, __fadd_rn(__fadd_rn(main[j][0], corr[j][0]), b0), c);
        p = update_pick(p, __fadd_rn(__fadd_rn(main[j][1], corr[j][1]), b1), c + 1);
        q = update_pick(q, __fadd_rn(__fadd_rn(main[j][2], corr[j][2]), b0), c);
        q = update_pick(q, __fadd_rn(__fadd_rn(main[j][3], corr[j][3]), b1), c + 1);
    }
    p = warp_min<4>(p);
    q = warp_min<4>(q);

    const int ox = bx + p0;
    const int64_t base = (int64_t(n) * g.oh + oy) * g.ow;
    if (sub == 0) {
        if (ox < g.ow) {
            if (!isfinite(p.value)) p = recompute_site(x, weight, bias, g, n, oy, ox);
            store_result<Save>(p, base + ox, out, first, winners);
        }
        if (ox + 8 < g.ow) {
            if (!isfinite(q.value)) q = recompute_site(x, weight, bias, g, n, oy, ox + 8);
            store_result<Save>(q, base + ox + 8, out, first, winners);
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
        // Pack on the current stream, so the launch always sees current weights.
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
    name="fused_a100_conv_min_tanh_tf32x3_tile4x16",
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
    import argparse
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline", metavar="PATH",
        help="Path to the supplied scalar-shared-load implementation.",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("original_conv_min", args.baseline)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        baseline = original.ModelNew(16, 64, 3).cuda().eval()
        baseline.load_state_dict(model.state_dict())

    def reference(x):
        if baseline is not None:
            return baseline(x)
        return model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()

    reference_conv = baseline.conv if baseline is not None else model.conv
    with torch.backends.cudnn.flags(allow_tf32=False):
        # Output geometries: 8x32 (full), 9x21 (partial), and 1x1.
        for ih, iw in ((10, 34), (11, 23), (3, 3)):
            x = torch.rand(2, 16, ih, iw, device="cuda", requires_grad=True)
            actual = model(x)
            expected = reference(x)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

            with torch.no_grad():
                c = model.conv
                saved_args = (
                    x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups, True
                )
                y, first, winners = _ext.fused_conv_min_forward(*saved_args)
                if baseline is not None:
                    old_y, old_first, old_winners = (
                        original._ext.fused_conv_min_forward(*saved_args)
                    )
                    # Same operands and accumulation order: check the raw bits.
                    torch.testing.assert_close(
                        y.view(torch.int32), old_y.view(torch.int32), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        first.view(torch.int32), old_first.view(torch.int32),
                        rtol=0, atol=0,
                    )
                else:
                    old_winners = c(x).min(dim=1, keepdim=True).indices.to(torch.int32)
                torch.testing.assert_close(winners, old_winners, rtol=0, atol=0)

                inference = model(x)
                torch.testing.assert_close(
                    inference.view(torch.int32), y.view(torch.int32), rtol=0, atol=0
                )

            grad_out = torch.randn_like(actual)
            actual_grads = torch.autograd.grad(
                actual, (x, model.conv.weight, model.conv.bias), grad_out
            )
            expected_grads = torch.autograd.grad(
                expected, (x, reference_conv.weight, reference_conv.bias), grad_out
            )
            for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                torch.testing.assert_close(
                    actual_grad, expected_grad, rtol=2e-5, atol=5e-6
                )

    # For assembly inspection, run cuobjdump --dump-sass on this .so and
    # inspect the tensor_conv K loop for two LDSM instructions and for spills.
    print(f"Extension for SASS inspection: {_ext.__file__}")

    x = torch.rand(128, 16, 256, 256, device="cuda")
    with torch.inference_mode():
        with torch.backends.cudnn.flags(allow_tf32=False):
            expected = reference(x)
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
        del expected

        def time_forward(module, iterations=30):
            for _ in range(8):
                module(x)
            torch.cuda.synchronize()

            # Time the entire forward, including the filter-pack launch.
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                module(x)
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) / iterations

        new_ms = time_forward(model)
        print(f"4x16 ldmatrix tile: {new_ms:.3f} ms/forward")
        if baseline is not None:
            old_ms = time_forward(baseline)
            print(f"Original: {old_ms:.3f} ms/forward; speedup: {old_ms / new_ms:.2f}x")
        else:
            print(f"Speedup versus the supplied 5.65 ms baseline: {5.65 / new_ms:.2f}x")
