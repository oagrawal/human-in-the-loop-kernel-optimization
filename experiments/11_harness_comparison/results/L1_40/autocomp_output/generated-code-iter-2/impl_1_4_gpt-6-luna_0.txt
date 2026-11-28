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

constexpr int kThreads = 256;
constexpr int kCacheLimit = 16384;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int64_t row_base = row * N;
    const bool cache_row = (N <= kCacheLimit);

    extern __shared__ float cached_x[];
    __shared__ float sums[kThreads];
    __shared__ float sums_sq[kThreads];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float v = x[row_base + i];
        if (cache_row) {
            cached_x[i] = v;
        }
        sum += v;
        sum_sq += v * v;
    }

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

    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float value = cache_row ? cached_x[i] : x[row_base + i];
        out[row_base + i] =
            (value - mean) * inv_std * weight[i] + bias[i];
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
    TORCH_CHECK(bias.numel() == N, "bias and weight sizes must match");

    const int64_t rows = x.numel() / N;
    TORCH_CHECK(rows > 0, "input must contain at least one row");
    TORCH_CHECK(rows <= 2147483647LL, "too many rows for CUDA grid");

    auto out = torch::empty(x.sizes(), x.options().requires_grad(false));

    const bool cache_row = (N <= kCacheLimit);
    const size_t shared_bytes =
        cache_row ? static_cast<size_t>(N) * sizeof(float) : 0;

    if (cache_row) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_layer_norm_kernel<<<
        static_cast<unsigned int>(rows),
        kThreads,
        shared_bytes,
        stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_layer_norm_ext = load_inline(
    name="fused_custom_layer_norm",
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
