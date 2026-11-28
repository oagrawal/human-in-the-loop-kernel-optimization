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
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ void reduce_pair(
    float& sum,
    float& sum_sq,
    float* warp_sums,
    float* warp_sums_sq)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sums_sq[warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0) {
        float s = lane < kWarps ? warp_sums[lane] : 0.0f;
        float q = lane < kWarps ? warp_sums_sq[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, offset);
            q += __shfl_down_sync(0xffffffff, q, offset);
        }

        if (lane == 0) {
            warp_sums[0] = s;
            warp_sums_sq[0] = q;
        }
    }
    __syncthreads();

    sum = warp_sums[0];
    sum_sq = warp_sums_sq[0];
}

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partials,
    int64_t N,
    int chunks)
{
    const int row = blockIdx.x / chunks;
    const int chunk = blockIdx.x % chunks;
    const int tid = threadIdx.x;
    const int64_t row_base = static_cast<int64_t>(row) * N;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    if ((N & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + row_base);
        const int64_t start4 =
            static_cast<int64_t>(chunk) * (kChunkSize / 4);
        const int64_t limit4 = N / 4;
        const int64_t candidate_end4 = start4 + kChunkSize / 4;
        const int64_t end4 =
            candidate_end4 < limit4 ? candidate_end4 : limit4;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;

        for (int64_t i = start4 + tid; i < end4; i += blockDim.x) {
            const float4 v = x4[i];
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
            q0 += v.x * v.x;
            q1 += v.y * v.y;
            q2 += v.z * v.z;
            q3 += v.w * v.w;
        }

        sum = (s0 + s1) + (s2 + s3);
        sum_sq = (q0 + q1) + (q2 + q3);
    } else {
        const int64_t start = static_cast<int64_t>(chunk) * kChunkSize;
        const int64_t candidate_end = start + kChunkSize;
        const int64_t end = candidate_end < N ? candidate_end : N;

        for (int64_t i = start + tid; i < end; i += blockDim.x) {
            const float v = x[row_base + i];
            sum += v;
            sum_sq += v * v;
        }
    }

    __shared__ float warp_sums[kWarps];
    __shared__ float warp_sums_sq[kWarps];
    reduce_pair(sum, sum_sq, warp_sums, warp_sums_sq);

    if (tid == 0) {
        const int64_t offset =
            (static_cast<int64_t>(row) * chunks + chunk) * 2;
        partials[offset] = sum;
        partials[offset + 1] = sum_sq;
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

    __shared__ float warp_sums[kWarps];
    __shared__ float warp_sums_sq[kWarps];
    reduce_pair(sum, sum_sq, warp_sums, warp_sums_sq);

    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    if (tid == 0) {
        const float mean = sum / static_cast<float>(N);
        float variance = sum_sq / static_cast<float>(N) - mean * mean;
        variance = fmaxf(variance, 0.0f);
        mean_shared = mean;
        inv_std_shared = rsqrtf(variance + 1.0e-5f);
    }
    __syncthreads();

    const float mean = mean_shared;
    const float inv_std = inv_std_shared;
    const int64_t row_base = static_cast<int64_t>(row) * N;

    if ((N & 3) == 0) {
        const int64_t start4 =
            static_cast<int64_t>(chunk) * (kChunkSize / 4);
        const int64_t limit4 = N / 4;
        const int64_t candidate_end4 = start4 + kChunkSize / 4;
        const int64_t end4 =
            candidate_end4 < limit4 ? candidate_end4 : limit4;

        const float4* x4 =
            reinterpret_cast<const float4*>(x + row_base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* out4 = reinterpret_cast<float4*>(out + row_base);

        for (int64_t i = start4 + tid; i < end4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            const float4 bv = b4[i];

            float4 ov;
            ov.x = (xv.x - mean) * inv_std * wv.x + bv.x;
            ov.y = (xv.y - mean) * inv_std * wv.y + bv.y;
            ov.z = (xv.z - mean) * inv_std * wv.z + bv.z;
            ov.w = (xv.w - mean) * inv_std * wv.w + bv.w;
            out4[i] = ov;
        }
    } else {
        const int64_t start = static_cast<int64_t>(chunk) * kChunkSize;
        const int64_t candidate_end = start + kChunkSize;
        const int64_t end = candidate_end < N ? candidate_end : N;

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
    name="custom_large_layer_norm_vectorized",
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
