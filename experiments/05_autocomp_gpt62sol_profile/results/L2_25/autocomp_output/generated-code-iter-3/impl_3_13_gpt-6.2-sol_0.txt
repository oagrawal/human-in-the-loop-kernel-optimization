import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> fused_nhwc_epilogue(
    const torch::Tensor& z, const torch::Tensor& bias, bool save_aux);
"""


_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kGroups = 4;
constexpr int kThreads = 256;
constexpr int kPixels = kThreads / kGroups;

__device__ __forceinline__ void update_local(
    float value, int channel, float& best, int& index)
{
    // Channels within a group are visited in increasing order.
    // An equal value cannot win, and the first NaN beats every number.
    if (!(best <= value) && !isnan(best)) {
        best = value;
        index = channel;
    }
}

__device__ __forceinline__ bool wins_merge(
    float value, int channel, float best, int index)
{
    // Groups visit interleaved channels. Compare indices on ties,
    // including signed zero, all +inf, and multiple NaNs.
    if (isnan(value)) {
        return !isnan(best) || channel < index;
    }
    return value < best || (value == best && channel < index);
}

__device__ __forceinline__ int shared_slot(int pixel, int group)
{
    // Permute the four slots within each pixel. Producer warps write
    // distinct banks, and consumer warps read distinct banks for each g.
    return 4 * pixel + (group ^ ((pixel >> 3) & 3));
}

template <int V, bool VectorBias>
__device__ __forceinline__ void consume(
    const float* __restrict__ pixel,
    const float* __restrict__ bias,
    int c,
    float& best,
    int& index)
{
    if constexpr (V == 4) {
        const float4 v = *reinterpret_cast<const float4*>(pixel + c);
        float4 b;
        if constexpr (VectorBias) {
            b = *reinterpret_cast<const float4*>(bias + c);
        } else {
            b = make_float4(bias[c], bias[c + 1], bias[c + 2], bias[c + 3]);
        }
        update_local(v.x + b.x, c,     best, index);
        update_local(v.y + b.y, c + 1, best, index);
        update_local(v.z + b.z, c + 2, best, index);
        update_local(v.w + b.w, c + 3, best, index);
    } else {
        update_local(pixel[c] + bias[c], c, best, index);
    }
}

template <int V, bool Save, bool Fixed64, bool VectorBias = false>
__global__ void nhwc_epilogue_kernel(
    const float* __restrict__ z,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ first_tanh,
    int* __restrict__ argmin,
    int channels,
    int64_t pixels)
{
    __shared__ float partial[kThreads];
    __shared__ int partial_index[kThreads];

    const int t = threadIdx.x;
    const int group = t & (kGroups - 1);
    const int local_pixel = t / kGroups;
    const int64_t block_pixel = static_cast<int64_t>(blockIdx.x) * kPixels;
    const int64_t p = block_pixel + local_pixel;
    const int stride = Fixed64 ? 64 : channels;

    // Four adjacent threads read neighboring channel vectors of a pixel.
    if (p < pixels) {
        const float* pixel = z + p * stride;
        const int c0 = group * V;
        float best = CUDART_INF_F;
        int index = c0 < stride ? c0 : stride;

        if constexpr (Fixed64) {
            static_assert(V == 4, "the 64-channel path uses float4");
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                consume<4, VectorBias>(pixel, bias, c0 + 16 * i, best, index);
            }
        } else {
            for (int64_t c = c0; c < stride; c += kGroups * V) {
                consume<V, VectorBias>(
                    pixel, bias, static_cast<int>(c), best, index);
            }
        }

        const int slot = shared_slot(local_pixel, group);
        partial[slot] = best;
        partial_index[slot] = index;
    }

    __syncthreads();

    // The first two warps merge one pixel per lane and write contiguous output.
    const int64_t dst = block_pixel + t;
    if (t < kPixels && dst < pixels) {
        const int slot = shared_slot(t, 0);
        float best = partial[slot];
        int index = partial_index[slot];

        #pragma unroll
        for (int g = 1; g < kGroups; ++g) {
            const int other = shared_slot(t, g);
            const float value = partial[other];
            const int channel = partial_index[other];
            if (wins_merge(value, channel, best, index)) {
                best = value;
                index = channel;
            }
        }

        const float first = tanhf(best);
        out[dst] = tanhf(first);
        if constexpr (Save) {
            first_tanh[dst] = first;
            argmin[dst] = index;
        }
    }
}

template <bool Save>
void launch(
    const torch::Tensor& z,
    const torch::Tensor& bias,
    const torch::Tensor& out,
    const torch::Tensor& first,
    const torch::Tensor& indices,
    cudaStream_t stream)
{
    const int channels = static_cast<int>(z.size(1));
    const int64_t pixels = out.numel();
    const int64_t blocks = 1 + (pixels - 1) / kPixels;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(),
                "epilogue grid is too large");

    const auto grid = static_cast<unsigned int>(blocks);
    const float* src = z.data_ptr<float>();
    const float* b = bias.data_ptr<float>();
    float* dst = out.data_ptr<float>();
    float* first_ptr = nullptr;
    int* index_ptr = nullptr;
    if constexpr (Save) {
        first_ptr = first.data_ptr<float>();
        index_ptr = indices.data_ptr<int>();
    }

    const bool vectorized = channels % 4 == 0 &&
        (reinterpret_cast<std::uintptr_t>(src) & 15) == 0;
    const bool aligned_bias = (reinterpret_cast<std::uintptr_t>(b) & 15) == 0;

    if (vectorized && channels == 64 && aligned_bias) {
        nhwc_epilogue_kernel<4, Save, true, true>
            <<<grid, kThreads, 0, stream>>>(
                src, b, dst, first_ptr, index_ptr, channels, pixels);
    } else if (vectorized) {
        nhwc_epilogue_kernel<4, Save, false>
            <<<grid, kThreads, 0, stream>>>(
                src, b, dst, first_ptr, index_ptr, channels, pixels);
    } else {
        nhwc_epilogue_kernel<1, Save, false>
            <<<grid, kThreads, 0, stream>>>(
                src, b, dst, first_ptr, index_ptr, channels, pixels);
    }
}

}  // namespace

std::vector<torch::Tensor> fused_nhwc_epilogue(
    const torch::Tensor& z, const torch::Tensor& bias, bool save_aux)
{
    TORCH_CHECK(z.is_cuda() && bias.device() == z.device(),
                "expected z and bias on the same CUDA device");
    TORCH_CHECK(z.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "the fused epilogue expects FP32 tensors");
    TORCH_CHECK(z.dim() == 4 && bias.dim() == 1 &&
                z.size(1) > 0 && z.size(1) == bias.size(0) &&
                z.size(1) <= std::numeric_limits<int>::max(),
                "invalid convolution output or channel bias shape");
    TORCH_CHECK(z.is_contiguous(at::MemoryFormat::ChannelsLast) &&
                bias.is_contiguous(),
                "expected channels-last output and contiguous bias");

    const c10::cuda::CUDAGuard guard(z.device());
    auto out = torch::empty({z.size(0), 1, z.size(2), z.size(3)}, z.options());
    torch::Tensor first, indices;
    if (save_aux) {
        first = torch::empty_like(out);
        indices = torch::empty(out.sizes(), out.options().dtype(at::kInt));
    }

    if (out.numel() != 0) {
        const auto stream =
            c10::cuda::getCurrentCUDAStream(z.get_device()).stream();
        if (save_aux) {
            launch<true>(z, bias, out, first, indices, stream);
        } else {
            launch<false>(z, bias, out, first, indices, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (save_aux) return {out, first, indices};
    return {out};
}
"""


_EXT = load_inline(
    name="conv_bias_min_tanh2_nhwc_swizzled_fp32",
    cpp_sources=_CPP,
    cuda_sources=_CUDA,
    functions=["fused_nhwc_epilogue"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class _FusedEpilogueNHWC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bias):
        out, first, indices = _EXT.fused_nhwc_epilogue(z, bias, True)
        ctx.save_for_backward(out, first, indices)
        ctx.conv_shape = z.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        out, first, indices = ctx.saved_tensors
        grad_min = grad_out * (1 - out.square()) * (1 - first.square())

        grad_z = torch.empty(
            ctx.conv_shape,
            dtype=grad_min.dtype,
            device=grad_min.device,
            memory_format=torch.channels_last,
        ).zero_()
        grad_z.scatter_(1, indices.to(torch.long), grad_min)

        need_z, need_bias = ctx.needs_input_grad
        grad_bias = grad_z.sum(dim=(0, 2, 3)) if need_bias else None
        return grad_z if need_z else None, grad_bias


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        conv = self.conv
        # Keep the input conversion inside forward so end-to-end timing
        # includes its cost when the caller supplies NCHW storage.
        x = x.contiguous(memory_format=torch.channels_last)
        z = F.conv2d(
            x, conv.weight, None,
            conv.stride, conv.padding, conv.dilation, conv.groups,
        )
        # No copy when cuDNN already produces channels-last output.
        z = z.contiguous(memory_format=torch.channels_last)
        bias = conv.bias.contiguous()

        if torch.is_grad_enabled() and (z.requires_grad or bias.requires_grad):
            return _FusedEpilogueNHWC.apply(z, bias)
        return _EXT.fused_nhwc_epilogue(z, bias, False)[0]
