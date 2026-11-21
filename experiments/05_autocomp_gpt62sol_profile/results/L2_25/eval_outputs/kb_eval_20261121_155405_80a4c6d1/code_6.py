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
constexpr int kTileY = 4;
constexpr int kTileX = 16;
constexpr int kPatchRows = kTileY + 2;
constexpr int kPatchCols = kTileX + 2;
constexpr int kPitch = 20;  // Measured in uint2 entries.
constexpr int kKTiles = 18;
constexpr int kNTiles = 8;
constexpr int kHalfNTiles = kNTiles / 2;
constexpr int kPacked = kKTiles * kNTiles * 32;

struct Geometry {
    int n, ci, ih, iw, co, kh, kw, oh, ow;
    int sy, sx, py, px, dy, dx, groups;
};

struct alignas(8) Pick {
    float value;
    int channel;
};

__device__ __forceinline__ Pick update_pick(Pick p, float v, int c) {
    return (!(v >= p.value) && !isnan(p.value)) ? Pick{v, c} : p;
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
        const Pick q{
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
                    sum = __fmaf_rn(
                        row[ix], kernel[int64_t(r) * g.kw + s], sum);
                }
            }
        }
    }
    return sum;
}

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
__device__ __forceinline__ unsigned to_tf32(float v) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(v));
    return bits;
}

__device__ __forceinline__ unsigned residual(float v, unsigned hi) {
    return to_tf32(__fsub_rn(v, __uint_as_float(hi)));
}

__device__ __forceinline__ void mma(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 load_patch(const uint2* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    uint2 v;
    asm("ld.shared.v2.b32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
    return v;
}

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

template <bool Save>
__device__ __forceinline__ void finish_site(
    Pick p, int n, int oy, int ox, const Geometry& g,
    const float* x, const float* w, const float* bias,
    float* out, float* first, int* winners) {
    if (ox < g.ow) {
        if (!isfinite(p.value)) p = recompute_site(x, w, bias, g, n, oy, ox);
        const int64_t i = (int64_t(n) * g.oh + oy) * g.ow + ox;
        store_result<Save>(p, i, out, first, winners);
    }
}
#endif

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

template <bool Save>
__global__ __launch_bounds__(kThreads, 4) void tensor_conv(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const uint4* __restrict__ packed,
    float* __restrict__ out,
    float* __restrict__ first,
    int* __restrict__ winners,
    const __grid_constant__ Geometry g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // A pitch of 20 shifts adjacent K lanes by four uint2 slots modulo
    // the 16 slots in a 128-byte shared-memory transaction.
    __shared__ uint2 patch[kPatchRows * 16 * kPitch];
    __shared__ Pick peer_min[kTileY][kTileX];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    const int sub = lane & 3;
    const int ch_half = warp & 1;
    const int row0 = warp & ~1;
    const int first_j = ch_half * kHalfNTiles;
    const int n = blockIdx.z;
    const int by = kTileY * int(blockIdx.y);
    const int bx = kTileX * int(blockIdx.x);

    if (lane < kPatchCols) {
        const int ix = bx + lane;
        const int64_t plane = int64_t(g.ih) * g.iw;
        const int64_t batch_base = int64_t(n) * 16 * plane;
        for (int line = warp; line < kPatchRows * 16; line += kWarps) {
            const int iy = by + (line >> 4);
            const int ic = line & 15;
            float v = 0.0f;
            if (iy < g.ih && ix < g.iw) {
                v = x[batch_base + ic * plane + int64_t(iy) * g.iw + ix];
            }
            const unsigned hi = to_tf32(v);
            patch[line * kPitch + lane] = make_uint2(hi, residual(v, hi));
        }
    }
    __syncthreads();

    // Each warp computes two rows and 32 channels: 64 accumulators per lane.
    float main0[kHalfNTiles][4] = {};
    float corr0[kHalfNTiles][4] = {};
    float main1[kHalfNTiles][4] = {};
    float corr1[kHalfNTiles][4] = {};

    const uint4* filters = packed + first_j * 32 + lane;
    #pragma unroll 1
    for (int k = 0; k < kKTiles; ++k) {
        const int tap = k >> 1;
        const int r = tap / 3;
        const int s = tap - 3 * r;
        const int ic = (k & 1) * 8 + sub;
        const int a = ((row0 + r) * 16 + ic) * kPitch + quad + s;
        const int b = a + 16 * kPitch;

        const uint2 a0 = load_patch(patch + a);
        const uint2 a1 = load_patch(patch + a + 8);
        const uint2 a2 = load_patch(patch + a + 4 * kPitch);
        const uint2 a3 = load_patch(patch + a + 4 * kPitch + 8);
        const uint2 b0 = load_patch(patch + b);
        const uint2 b1 = load_patch(patch + b + 8);
        const uint2 b2 = load_patch(patch + b + 4 * kPitch);
        const uint2 b3 = load_patch(patch + b + 4 * kPitch + 8);

        #pragma unroll
        for (int j = 0; j < kHalfNTiles; ++j) {
            // One packed load feeds both output rows.
            const uint4 f = __ldg(filters + j * 32);
            mma(main0[j], a0.x, a1.x, a2.x, a3.x, f.x, f.y);
            mma(main1[j], b0.x, b1.x, b2.x, b3.x, f.x, f.y);
            mma(corr0[j], a0.x, a1.x, a2.x, a3.x, f.z, f.w);
            mma(corr1[j], b0.x, b1.x, b2.x, b3.x, f.z, f.w);
            mma(corr0[j], a0.y, a1.y, a2.y, a3.y, f.x, f.y);
            mma(corr1[j], b0.y, b1.y, b2.y, b3.y, f.x, f.y);
        }
        filters += kNTiles * 32;
    }

    const int first_c = first_j * 8 + sub * 2;
    Pick p0{CUDART_INF_F, first_c};
    Pick q0 = p0;
    Pick p1 = p0;
    Pick q1 = p0;

    #pragma unroll
    for (int j = 0; j < kHalfNTiles; ++j) {
        const int c = first_c + j * 8;
        const float u = bias[c];
        const float v = bias[c + 1];
        p0 = update_pick(p0, __fadd_rn(__fadd_rn(main0[j][0], corr0[j][0]), u), c);
        p0 = update_pick(p0, __fadd_rn(__fadd_rn(main0[j][1], corr0[j][1]), v), c + 1);
        q0 = update_pick(q0, __fadd_rn(__fadd_rn(main0[j][2], corr0[j][2]), u), c);
        q0 = update_pick(q0, __fadd_rn(__fadd_rn(main0[j][3], corr0[j][3]), v), c + 1);
        p1 = update_pick(p1, __fadd_rn(__fadd_rn(main1[j][0], corr1[j][0]), u), c);
        p1 = update_pick(p1, __fadd_rn(__fadd_rn(main1[j][1], corr1[j][1]), v), c + 1);
        q1 = update_pick(q1, __fadd_rn(__fadd_rn(main1[j][2], corr1[j][2]), u), c);
        q1 = update_pick(q1, __fadd_rn(__fadd_rn(main1[j][3], corr1[j][3]), v), c + 1);
    }

    p0 = warp_min<4>(p0);
    q0 = warp_min<4>(q0);
    p1 = warp_min<4>(p1);
    q1 = warp_min<4>(q1);

    // Keep one row in registers and publish the other to the partner warp.
    // Both warps then finish one row each.
    const int own_row = row0 + ch_half;
    const Pick own_p = ch_half ? p1 : p0;
    const Pick own_q = ch_half ? q1 : q0;
    if (sub == 0) {
        const int other_row = row0 + (ch_half ^ 1);
        peer_min[other_row][quad] = ch_half ? p0 : p1;
        peer_min[other_row][quad + 8] = ch_half ? q0 : q1;
    }
    __syncthreads();  // Partial tiles must reach this barrier too.

    const int oy = by + own_row;
    if (sub == 0 && oy < g.oh) {
        const int ox = bx + quad;
        finish_site<Save>(merge_pick(own_p, peer_min[own_row][quad]),
                          n, oy, ox, g, x, weight, bias, out, first, winners);
        finish_site<Save>(merge_pick(own_q, peer_min[own_row][quad + 8]),
                          n, oy, ox + 8, g, x, weight, bias, out, first, winners);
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
            (g.oh + kTileY - 1) / kTileY, g.n);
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
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() &&
                bias.device() == x.device(),
                "expected input, weight, and bias on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected FP32 tensors");
    TORCH_CHECK(x.dim() == 4 && weight.dim() == 4 && bias.dim() == 1,
                "expected NCHW input, OIHW weight, and 1-D bias");
    TORCH_CHECK(stride.size() == 2 && padding.size() == 2 && dilation.size() == 2 &&
                stride[0] > 0 && stride[1] > 0 && padding[0] >= 0 && padding[1] >= 0 &&
                dilation[0] > 0 && dilation[1] > 0, "invalid convolution geometry");

    constexpr auto imax = std::numeric_limits<int>::max();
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
        int(padding[0]), int(padding[1]), int(dilation[0]), int(dilation[1]),
        int(groups)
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
            g.n <= 65535 && g.oh <= 65535 && g.ow <= imax - 64 &&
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
    name="fused_a100_conv_min_tanh_tf32x3_retile_row_exchange",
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

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    cli = parser.parse_args()

    torch.manual_seed(0)
    model = ModelNew(16, 64, 3).cuda().eval()
    x = torch.rand(128, 16, 256, 256, device="cuda")

    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        expected = model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()
        torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=2e-6)
    del expected

    # 15 x 35 output: the bottom and right tiles are both partial.
    xp = torch.rand(1, 16, 17, 37, device="cuda", requires_grad=True)
    c = model.conv
    with torch.enable_grad(), torch.backends.cudnn.flags(allow_tf32=False):
        actual = model(xp)
        ref_conv = c(xp)
        ref_min, ref_winners = ref_conv.min(dim=1, keepdim=True)
        ref_first = ref_min.tanh()
        expected = ref_first.tanh()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

        with torch.no_grad():
            saved_out, saved_first, winners = _ext.fused_conv_min_forward(
                xp, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups, True
            )
            torch.testing.assert_close(saved_out, actual, rtol=0, atol=0)
            torch.testing.assert_close(saved_first, ref_first, rtol=1e-5, atol=2e-6)
            lowest = ref_conv.topk(2, dim=1, largest=False, sorted=True).values
            stable = (lowest[:, 1:2] - lowest[:, :1]) > 8e-6
            assert stable.any().item()
            torch.testing.assert_close(winners[stable].long(), ref_winners[stable])
            upstream = torch.randn_like(expected).masked_fill(~stable, 0.0)

        params = (xp, c.weight, c.bias)
        got = torch.autograd.grad(actual, params, upstream)
        want = torch.autograd.grad(expected, params, upstream)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    print("Passed full-FP32 forward and partial-tile forward/backward checks.")

    with torch.inference_mode():
        for _ in range(8):
            model(x)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            model(x)
        stop.record()
        stop.synchronize()
        mean_ms = start.elapsed_time(stop) / 30
        print(f"Complete forward: {mean_ms:.3f} ms (baseline: 5.700 ms)")

        if cli.profile:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                for _ in range(5):
                    model(x)
                torch.cuda.synchronize()

            kernels = [
                e for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
                and "tensor_conv" in e.name
            ]
            if not kernels:
                raise RuntimeError("Profiler did not capture tensor_conv")
            mean_ms = sum(e.device_time_total for e in kernels) / (1000 * len(kernels))
            print(f"tensor_conv<false>: {mean_ms:.3f} ms (baseline: 5.450 ms)")
            # Compare the packed LDG and local-memory traffic against the
            # original kernel with Nsight Compute's Source and Memory sections.
