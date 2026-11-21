import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <tuple>
#include <vector>

std::vector<at::Tensor> fused_forward_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save);

std::tuple<at::Tensor, at::Tensor> fused_backward_cuda(
    const at::Tensor& dy, const at::Tensor& y, const at::Tensor& t1,
    const at::Tensor& winner, int64_t channels, bool need_x, bool need_bias);
"""

_CUDA = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

constexpr int THREADS = 128;
constexpr int TILE = 4 * THREADS;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_CACHED_BIAS = 256;

struct Geometry {
    int plane;
    int tiles;
    int blocks;
};

Geometry geometry(const at::Tensor& x) {
    const int64_t plane = x.size(2) * x.size(3);
    TORCH_CHECK(plane > 0 && plane <= INT_MAX - TILE,
                "Unsupported spatial plane size");
    const int64_t tiles = (plane + TILE - 1) / TILE;
    TORCH_CHECK(x.size(0) <= INT_MAX / tiles, "Too many spatial tiles");
    return {int(plane), int(tiles), int(x.size(0) * tiles)};
}

template <bool Save>
__device__ __forceinline__ void update_min(
    float v, int channel, float& best, int& winner) {
    // An unordered comparison selects a new NaN, but a stored NaN always
    // wins. For equal values, including signed zeros, keep the earlier one.
    if ((best == best) && !(best <= v)) {
        best = v;
        if constexpr (Save) winner = channel;
    }
}

template <bool Save, bool Vec, int FixedC, typename Index>
__global__ void fused_post_forward_kernel(
    const float* __restrict__ x, const float* __restrict__ bias,
    float* __restrict__ y, float* __restrict__ first,
    Index* __restrict__ winner, int channels, int plane, int tiles) {

    extern __shared__ float cached_bias[];
    const int tid = threadIdx.x;
    const int nc = FixedC ? FixedC : channels;
    const bool cache_bias = nc <= MAX_CACHED_BIAS;
    if (cache_bias) {
        for (int c = tid; c < nc; c += THREADS)
            cached_bias[c] = bias[c];
        __syncthreads();
    }

    const int block = blockIdx.x;
    const int n = block / tiles;
    const int tile = block - n * tiles;
    // The scalar specialization stripes the four positions across the
    // block so its individual loads remain coalesced on unaligned planes.
    const int p = tile * TILE + (Vec ? 4 * tid : tid);
    constexpr int STEP = Vec ? 1 : THREADS;
    if (p >= plane) return;

    const int64_t out_base = int64_t(n) * plane + p;
    const float* src = x + int64_t(n) * nc * plane + p;

    float best[4] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
    int arg[4] = {0, 0, 0, 0};

    #pragma unroll 4
    for (int c = 0; c < nc; ++c) {
        const float b = cache_bias ? cached_bias[c] : bias[c];
        const float* q = src + int64_t(c) * plane;
        if constexpr (Vec) {
            const float4 v = *reinterpret_cast<const float4*>(q);
            update_min<Save>(v.x + b, c, best[0], arg[0]);
            update_min<Save>(v.y + b, c, best[1], arg[1]);
            update_min<Save>(v.z + b, c, best[2], arg[2]);
            update_min<Save>(v.w + b, c, best[3], arg[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (p + j * STEP < plane)
                    update_min<Save>(q[j * STEP] + b, c, best[j], arg[j]);
            }
        }
    }

    if constexpr (Vec) {
        const float4 t = make_float4(tanhf(best[0]), tanhf(best[1]),
                                    tanhf(best[2]), tanhf(best[3]));
        *reinterpret_cast<float4*>(y + out_base) =
            make_float4(tanhf(t.x), tanhf(t.y), tanhf(t.z), tanhf(t.w));
        if constexpr (Save) {
            *reinterpret_cast<float4*>(first + out_base) = t;
            if constexpr (std::is_same_v<Index, uint8_t>) {
                *reinterpret_cast<uchar4*>(winner + out_base) =
                    make_uchar4(arg[0], arg[1], arg[2], arg[3]);
            } else {
                *reinterpret_cast<int4*>(winner + out_base) =
                    make_int4(arg[0], arg[1], arg[2], arg[3]);
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (p + j * STEP < plane) {
                const int64_t k = out_base + j * STEP;
                const float t = tanhf(best[j]);
                y[k] = tanhf(t);
                if constexpr (Save) {
                    first[k] = t;
                    winner[k] = static_cast<Index>(arg[j]);
                }
            }
        }
    }
}

template <bool Save, bool Vec, typename Index>
void launch_forward(
    const at::Tensor& x, const at::Tensor& bias, at::Tensor& y,
    at::Tensor& t1, at::Tensor& winner, Geometry g, cudaStream_t stream) {
    const int nc = static_cast<int>(x.size(1));
    const size_t smem = nc <= MAX_CACHED_BIAS ? nc * sizeof(float) : 0;
    float* t1_ptr = Save ? t1.data_ptr<float>() : nullptr;
    Index* idx_ptr = Save ? winner.data_ptr<Index>() : nullptr;

    if (nc == 64) {
        fused_post_forward_kernel<Save, Vec, 64, Index>
            <<<g.blocks, THREADS, smem, stream>>>(
                x.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(),
                t1_ptr, idx_ptr, nc, g.plane, g.tiles);
    } else {
        fused_post_forward_kernel<Save, Vec, 0, Index>
            <<<g.blocks, THREADS, smem, stream>>>(
                x.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(),
                t1_ptr, idx_ptr, nc, g.plane, g.tiles);
    }
}

// BiasMode: 0 = no bias gradient, 1 = block partials, 2 = global atomics
// for channel counts too large for the warp-private shared histograms.
template <typename Index, int BiasMode>
__global__ void fused_post_backward_kernel(
    const float* __restrict__ dy, const float* __restrict__ y,
    const float* __restrict__ first, const Index* __restrict__ winner,
    float* __restrict__ dx, float* __restrict__ bias_accum,
    int channels, int plane, int tiles) {

    extern __shared__ float hist[];
    const int tid = threadIdx.x;
    if constexpr (BiasMode == 1) {
        for (int i = tid; i < WARPS * channels; i += THREADS)
            hist[i] = 0.0f;
        __syncthreads();
    }

    const int block = blockIdx.x;
    const int n = block / tiles;
    const int p = (block - n * tiles) * TILE + tid;
    const int64_t out_batch = int64_t(n) * plane;
    const int64_t in_batch = out_batch * channels;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = p + j * THREADS;
        if (s < plane) {
            const int64_t k = out_batch + s;
            const float a = y[k];
            const float b = first[k];
            const float g = (dy[k] * fmaf(-a, a, 1.0f)) * fmaf(-b, b, 1.0f);
            const int c = winner[k];
            if (dx != nullptr)
                dx[in_batch + int64_t(c) * plane + s] = g;
            if constexpr (BiasMode == 1)
                atomicAdd(hist + (tid / 32) * channels + c, g);
            if constexpr (BiasMode == 2)
                atomicAdd(bias_accum + c, g);
        }
    }

    if constexpr (BiasMode == 1) {
        __syncthreads();
        for (int c = tid; c < channels; c += THREADS) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w)
                sum += hist[w * channels + c];
            bias_accum[int64_t(block) * channels + c] = sum;
        }
    }
}

__global__ void finish_bias_gradient_kernel(
    const float* __restrict__ partial, float* __restrict__ db,
    int channels, int blocks) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    __shared__ float warp_sum[WARPS];

    float sum = 0.0f;
    for (int row = tid; row < blocks; row += THREADS)
        sum += partial[int64_t(row) * channels + c];

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (lane == 0)
        warp_sum[tid / 32] = sum;
    __syncthreads();

    if (tid < 32) {
        sum = lane < WARPS ? warp_sum[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0)
            db[c] = sum;
    }
}

template <typename Index, int BiasMode>
void launch_backward(
    const at::Tensor& dy, const at::Tensor& y, const at::Tensor& first,
    const at::Tensor& winner, at::Tensor& dx, float* bias_accum,
    int nc, Geometry g, cudaStream_t stream) {
    const size_t smem = BiasMode == 1 ? WARPS * nc * sizeof(float) : 0;
    fused_post_backward_kernel<Index, BiasMode>
        <<<g.blocks, THREADS, smem, stream>>>(
            dy.data_ptr<float>(), y.data_ptr<float>(), first.data_ptr<float>(),
            winner.data_ptr<Index>(), dx.defined() ? dx.data_ptr<float>() : nullptr,
            bias_accum, nc, g.plane, g.tiles);
}

}  // namespace

std::vector<at::Tensor> fused_forward_cuda(
    const at::Tensor& x, const at::Tensor& bias, bool save) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.is_contiguous() &&
                x.scalar_type() == at::kFloat,
                "Expected a contiguous CUDA FP32 NCHW convolution output");
    TORCH_CHECK(bias.device() == x.device() && bias.is_contiguous() &&
                bias.scalar_type() == at::kFloat && bias.dim() == 1 &&
                bias.numel() == x.size(1), "Expected a matching FP32 bias");
    TORCH_CHECK(x.size(1) > 0 && x.size(1) <= INT_MAX,
                "Unsupported channel count");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const Geometry g = geometry(x);
    const bool byte_indices = x.size(1) <= 256;
    auto y = at::empty({x.size(0), 1, x.size(2), x.size(3)}, x.options());
    at::Tensor first, winner;
    if (save) {
        first = at::empty_like(y);
        winner = at::empty(y.sizes(), x.options().dtype(
            byte_indices ? at::kByte : at::kInt));
    }

    if (g.blocks != 0) {
        const bool vec = (g.plane % 4 == 0) &&
            (reinterpret_cast<uintptr_t>(x.data_ptr<float>()) % alignof(float4) == 0);

        if (!save) {
            if (vec)
                launch_forward<false, true, uint8_t>(x, bias, y, first, winner, g, stream);
            else
                launch_forward<false, false, uint8_t>(x, bias, y, first, winner, g, stream);
        } else if (byte_indices) {
            if (vec)
                launch_forward<true, true, uint8_t>(x, bias, y, first, winner, g, stream);
            else
                launch_forward<true, false, uint8_t>(x, bias, y, first, winner, g, stream);
        } else {
            if (vec)
                launch_forward<true, true, int32_t>(x, bias, y, first, winner, g, stream);
            else
                launch_forward<true, false, int32_t>(x, bias, y, first, winner, g, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save) return {y, first, winner};
    return {y};
}

std::tuple<at::Tensor, at::Tensor> fused_backward_cuda(
    const at::Tensor& dy, const at::Tensor& y, const at::Tensor& t1,
    const at::Tensor& winner, int64_t channels, bool need_x, bool need_bias) {
    const c10::cuda::CUDAGuard guard(y.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(y.get_device()).stream();
    const Geometry g = geometry(y);
    const int nc = static_cast<int>(channels);

    at::Tensor dx, db, partial;
    if (need_x) {
        // Only the winning channel gets a gradient at each position.
        dx = at::zeros({y.size(0), channels, y.size(2), y.size(3)}, y.options());
    }
    const bool use_partials = need_bias && g.blocks != 0 && nc <= MAX_CACHED_BIAS;
    if (need_bias) {
        if (use_partials) {
            db = at::empty({channels}, y.options());
            partial = at::empty({g.blocks, channels}, y.options());
        } else {
            db = at::zeros({channels}, y.options());
        }
    }

    if (g.blocks != 0 && (need_x || need_bias)) {
        if (use_partials) {
            launch_backward<uint8_t, 1>(
                dy, y, t1, winner, dx, partial.data_ptr<float>(), nc, g, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            finish_bias_gradient_kernel<<<nc, THREADS, 0, stream>>>(
                partial.data_ptr<float>(), db.data_ptr<float>(), nc, g.blocks);
        } else if (need_bias) {
            launch_backward<int32_t, 2>(
                dy, y, t1, winner, dx, db.data_ptr<float>(), nc, g, stream);
        } else if (winner.scalar_type() == at::kByte) {
            launch_backward<uint8_t, 0>(
                dy, y, t1, winner, dx, nullptr, nc, g, stream);
        } else {
            launch_backward<int32_t, 0>(
                dy, y, t1, winner, dx, nullptr, nc, g, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {dx, db};
}
"""

_fused_post = load_inline(
    name="conv_bias_channel_min_two_tanh_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_forward_cuda", "fused_backward_cuda"],
    extra_cflags=["-O3", "-std=c++17"],
    extra_cuda_cflags=["-O3", "-std=c++17"],
    with_cuda=True,
    verbose=False,
)


class _FusedPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        y, first, winner = _fused_post.fused_forward_cuda(x, bias, True)
        ctx.channels = x.size(1)
        ctx.save_for_backward(y, first, winner)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        y, first, winner = ctx.saved_tensors
        return _fused_post.fused_backward_cuda(
            grad_output.contiguous(), y, first, winner, ctx.channels,
            ctx.needs_input_grad[0], ctx.needs_input_grad[1],
        )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        z = F.conv2d(
            x, conv.weight, None, conv.stride, conv.padding,
            conv.dilation, conv.groups,
        ).contiguous()
        bias = conv.bias.contiguous()
        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            return _FusedPost.apply(z, bias)
        return _fused_post.fused_forward_cuda(z, bias, False)[0]


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]


if __name__ == "__main__":
    torch.manual_seed(0)

    # Exercise vector and scalar loads, bias, ties, and first-NaN selection.
    for c, h, w in [(64, 4, 7), (7, 3, 5), (257, 3, 4)]:
        z = torch.randn(2, c, h, w, device="cuda")
        b = torch.randn(c, device="cuda")
        b[:4] = 0
        z[:, :, 0, :3] = 1
        z[:, :2, 0, 0] = -10
        z[:, 2:4, 0, 1] = float("nan")
        z[:, 0, 0, 2] = 0.0
        z[:, 1, 0, 2] = -0.0
        z, b = z.requires_grad_(), b.requires_grad_()
        ref = (z + b.view(1, -1, 1, 1)).min(dim=1, keepdim=True).values.tanh().tanh()
        got = _FusedPost.apply(z, b)
        infer = _fused_post.fused_forward_cuda(z, b, False)[0]
        torch.testing.assert_close(got, ref, equal_nan=True)
        torch.testing.assert_close(infer, ref, equal_nan=True)
        dy = torch.randn_like(ref)
        for a, expected in zip(
            torch.autograd.grad(got, (z, b), dy),
            torch.autograd.grad(ref, (z, b), dy),
        ):
            torch.testing.assert_close(a, expected, atol=2e-6, rtol=1e-5, equal_nan=True)

    model = ModelNew(*get_init_inputs()).cuda().eval()
    x = torch.rand(batch_size, in_channels, height, width, device="cuda")

    def reference():
        return model.conv(x).min(dim=1, keepdim=True).values.tanh().tanh()

    def fused():
        return model(x)

    def time_ms(fn, warmup=5, iterations=20):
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

    with torch.inference_mode():
        torch.testing.assert_close(fused(), reference(), atol=2e-5, rtol=1e-5)
        print(f"Reference: {time_ms(reference):.3f} ms")
        print(f"Fused:     {time_ms(fused):.3f} ms")

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            fused()
            torch.cuda.synchronize()

        post_launches = [
            event for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and "fused_post_forward_kernel" in event.name
        ]
        assert len(post_launches) == 1, "Expected exactly one fused post-op launch"
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
