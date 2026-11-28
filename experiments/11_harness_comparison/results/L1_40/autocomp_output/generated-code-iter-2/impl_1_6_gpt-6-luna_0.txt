import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
#include <torch/extension.h>

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_layer_norm_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kChunkSize = 16384;
constexpr int kThreads = 256;

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partials,
    int64_t N,
    int chunks)
{
    const int row = blockIdx.x / chunks;
    const int chunk = blockIdx.x % chunks;
    const int tid = threadIdx.x;

    const int64_t start = static_cast<int64_t>(chunk) * kChunkSize;
    const int64_t end = (start + kChunkSize < N) ? start + kChunkSize : N;
    const int64_t row_base = static_cast<int64_t>(row) * N;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Align the input address before issuing float4 loads. The prefix is
    // handled scalarly, so rows with arbitrary alignment remain supported.
    int64_t vector_start = start;
    int64_t prefix = (4 - ((row_base + start) & 3)) & 3;
    if (start + prefix > end) {
        prefix = end - start;
    }

    for (int64_t i = start + tid; i < start + prefix; i += blockDim.x) {
        const float v = x[row_base + i];
        sum += v;
        sum_sq += v * v;
    }

    vector_start += prefix;
    const int64_t vector_count = (end - vector_start) / 4;
    for (int64_t v = tid; v < vector_count; v += blockDim.x) {
        const float4 values =
            *reinterpret_cast<const float4*>(x + row_base + vector_start + 4 * v);

        sum += values.x;
        sum += values.y;
        sum += values.z;
        sum += values.w;

        sum_sq += values.x * values.x;
        sum_sq += values.y * values.y;
        sum_sq += values.z * values.z;
        sum_sq += values.w * values.w;
    }

    const int64_t tail_start = vector_start + vector_count * 4;
    for (int64_t i = tail_start + tid; i < end; i += blockDim.x) {
        const float v = x[row_base + i];
        sum += v;
        sum_sq += v * v;
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int64_t offset =
            (static_cast<int64_t>(row) * chunks + chunk) * 2;
        partials[offset] = sums[0];
        partials[offset + 1] = sums_sq[0];
    }
}

__global__ void normalize_affine_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ partials,
    float* __restrict__ out,
    int64_t N,
    int chunks)
{
    const int row = blockIdx.x / chunks;
    const int chunk = blockIdx.x % chunks;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = tid; c < chunks; c += blockDim.x) {
        const int64_t offset =
            (static_cast<int64_t>(row) * chunks + c) * 2;
        sum += partials[offset];
        sum_sq += partials[offset + 1];
    }

    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];
    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }

    const float mean = sums[0] / static_cast<float>(N);
    float variance = sums_sq[0] / static_cast<float>(N) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + 1.0e-5f);

    const int64_t start = static_cast<int64_t>(chunk) * kChunkSize;
    const int64_t end = (start + kChunkSize < N) ? start + kChunkSize : N;
    const int64_t row_base = static_cast<int64_t>(row) * N;

    // float4 accesses to x, weight, bias, and out are all aligned together
    // when the row base is aligned. Otherwise, use scalar accesses.
    if ((row_base & 3) == 0) {
        const int64_t vector_count = (end - start) / 4;
        for (int64_t v = tid; v < vector_count; v += blockDim.x) {
            const int64_t i = start + 4 * v;
            const float4 xv =
                *reinterpret_cast<const float4*>(x + row_base + i);
            const float4 wv =
                *reinterpret_cast<const float4*>(weight + i);
            const float4 bv =
                *reinterpret_cast<const float4*>(bias + i);

            float4 yv;
            yv.x = (xv.x - mean) * inv_std * wv.x + bv.x;
            yv.y = (xv.y - mean) * inv_std * wv.y + bv.y;
            yv.z = (xv.z - mean) * inv_std * wv.z + bv.z;
            yv.w = (xv.w - mean) * inv_std * wv.w + bv.w;

            *reinterpret_cast<float4*>(out + row_base + i) = yv;
        }

        const int64_t tail_start = start + vector_count * 4;
        for (int64_t i = tail_start + tid; i < end; i += blockDim.x) {
            const float value = x[row_base + i];
            out[row_base + i] =
                (value - mean) * inv_std * weight[i] + bias[i];
        }
    } else {
        for (int64_t i = start + tid; i < end; i += blockDim.x) {
            const float value = x[row_base + i];
            out[row_base + i] =
                (value - mean) * inv_std * weight[i] + bias[i];
        }
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be FP32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be FP32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be FP32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
                "weight and bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t N = weight.numel();
    TORCH_CHECK(N > 0 && x.numel() % N == 0,
                "input size must be divisible by normalized size");
    const int64_t rows = x.numel() / N;
    const int chunks = static_cast<int>((N + kChunkSize - 1) / kChunkSize);

    auto out = torch::empty(x.sizes(), x.options().requires_grad(false));
    auto partials = torch::empty(
        {rows, chunks, 2}, x.options().requires_grad(false));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int blocks = static_cast<int>(rows) * chunks;

    partial_stats_kernel<<<blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        partials.data_ptr<float>(),
        N,
        chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    normalize_affine_kernel<<<blocks, kThreads, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        partials.data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_layer_norm_ext = load_inline(
    name="custom_large_layer_norm_vec4",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda_src,
    functions=["layer_norm_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _layer_norm_ext.layer_norm_cuda(
            x.contiguous(),
            self.ln.weight,
            self.ln.bias,
        )
