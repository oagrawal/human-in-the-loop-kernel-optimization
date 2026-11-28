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
    m.def("layer_norm", &layer_norm_cuda, "Split-reduction LayerNorm (CUDA)");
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
constexpr int TILE = 16384;

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial,
    int64_t n,
    int chunks) {
    const int block = blockIdx.x;
    const int row = block / chunks;
    const int chunk = block - row * chunks;
    const int64_t start = static_cast<int64_t>(chunk) * TILE;
    const int64_t remaining = n - start;
    const int64_t length = remaining < TILE ? remaining : TILE;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    const int64_t row_base = static_cast<int64_t>(row) * n;
    for (int64_t i = tid; i < length; i += THREADS) {
        const float v = x[row_base + start + i];
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float sums[THREADS];
    __shared__ float sums_sq[THREADS];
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
        const int64_t offset =
            (static_cast<int64_t>(row) * chunks + chunk) * 2;
        partial[offset] = sums[0];
        partial[offset + 1] = sums_sq[0];
    }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ partial,
    float* __restrict__ y,
    int64_t n,
    int chunks,
    float eps) {
    const int block = blockIdx.x;
    const int row = block / chunks;
    const int chunk = block - row * chunks;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int j = tid; j < chunks; j += THREADS) {
        const int64_t offset = (static_cast<int64_t>(row) * chunks + j) * 2;
        sum += partial[offset];
        sum_sq += partial[offset + 1];
    }

    __shared__ float sums[THREADS];
    __shared__ float sums_sq[THREADS];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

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

    const int64_t start = static_cast<int64_t>(chunk) * TILE;
    const int64_t remaining = n - start;
    const int64_t length = remaining < TILE ? remaining : TILE;
    const int64_t row_base = static_cast<int64_t>(row) * n;

    for (int64_t i = tid; i < length; i += THREADS) {
        const int64_t idx = start + i;
        const float normalized = (x[row_base + idx] - mean_shared) * inv_std_shared;
        y[row_base + idx] = normalized * gamma[idx] + beta[idx];
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    double eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "only float32 input is supported");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(gamma.is_contiguous() && beta.is_contiguous(),
                "LayerNorm parameters must be contiguous");

    const int64_t n = gamma.numel();
    TORCH_CHECK(n > 0 && x.numel() % n == 0,
                "input size must be divisible by normalized size");

    const int64_t rows = x.numel() / n;
    const int chunks = static_cast<int>((n + TILE - 1) / TILE);
    const int blocks = static_cast<int>(rows) * chunks;

    auto y = torch::empty_like(x);
    auto partial = torch::empty({rows, chunks, 2}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    partial_stats_kernel<<<blocks, THREADS, 0, stream>>>(
        x.data_ptr<float>(),
        partial.data_ptr<float>(),
        n,
        chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    normalize_kernel<<<blocks, THREADS, 0, stream>>>(
        x.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        partial.data_ptr<float>(),
        y.data_ptr<float>(),
        n,
        chunks,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}
"""


_LAYER_NORM_EXT = load_inline(
    name="split_reduction_layer_norm_ext",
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
