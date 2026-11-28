import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("layer_norm", &layer_norm_cuda, "Fused LayerNorm (CUDA)");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int THREADS = 256;
constexpr int CACHE_LIMIT = 16384;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int64_t n,
    float eps,
    bool cache_input) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int64_t row_base = row * n;

    __shared__ float sums[THREADS];
    __shared__ float sums_sq[THREADS];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;
    extern __shared__ float cached_x[];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t i = tid; i < n; i += THREADS) {
        const float v = x[row_base + i];
        if (cache_input) {
            cached_x[i] = v;
        }
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
    }

    sums[tid] = sum;
    sums_sq[tid] = sum_sq;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sums_sq[tid] += sums_sq[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float mean = sums[0] / static_cast<float>(n);
        float variance = sums_sq[0] / static_cast<float>(n) - mean * mean;
        variance = fmaxf(variance, 0.0f);
        mean_shared = mean;
        inv_std_shared = rsqrtf(variance + eps);
    }
    __syncthreads();

    for (int64_t i = tid; i < n; i += THREADS) {
        const float v = cache_input ? cached_x[i] : x[row_base + i];
        const float normalized = (v - mean_shared) * inv_std_shared;
        y[row_base + i] = normalized * gamma[i] + beta[i];
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    double eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat,
                "only float32 input is supported");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(gamma.is_cuda() && beta.is_cuda(),
                "LayerNorm parameters must be CUDA tensors");
    TORCH_CHECK(gamma.scalar_type() == at::kFloat &&
                beta.scalar_type() == at::kFloat,
                "only float32 LayerNorm parameters are supported");
    TORCH_CHECK(gamma.is_contiguous() && beta.is_contiguous(),
                "LayerNorm parameters must be contiguous");
    TORCH_CHECK(gamma.numel() == beta.numel(),
                "gamma and beta must have the same number of elements");

    const int64_t n = gamma.numel();
    TORCH_CHECK(n > 0 && x.numel() % n == 0,
                "input size must be divisible by normalized size");

    const int64_t rows = x.numel() / n;
    auto y = torch::empty_like(x);
    if (rows == 0) {
        return y;
    }

    const bool cache_input = n <= CACHE_LIMIT;
    const size_t shared_bytes =
        cache_input ? static_cast<size_t>(n) * sizeof(float) : 0;

    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_layer_norm_kernel<<<
        static_cast<unsigned int>(rows),
        THREADS,
        shared_bytes,
        stream>>>(
            x.data_ptr<float>(),
            gamma.data_ptr<float>(),
            beta.data_ptr<float>(),
            y.data_ptr<float>(),
            n,
            static_cast<float>(eps),
            cache_input);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}
"""


_LAYER_NORM_EXT = load_inline(
    name="fused_layer_norm_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _LAYER_NORM_EXT.layer_norm(
            x, self.ln.weight, self.ln.bias, self.ln.eps
        )
