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
    m.def("layer_norm", &layer_norm_cuda, "Fused shared-memory LayerNorm (CUDA)");
}
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int64_t n,
    float eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t row_base = row * n;

    extern __shared__ float row_cache[];
    __shared__ float warp_sums[WARPS];
    __shared__ float warp_sums_sq[WARPS];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Load the row once, cache it, and accumulate statistics.
    for (int64_t i = tid; i < n; i += THREADS) {
        const float value = x[row_base + i];
        row_cache[i] = value;
        sum += value;
        sum_sq = fmaf(value, value, sum_sq);
    }

    sum = warp_sum(sum);
    sum_sq = warp_sum(sum_sq);

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sums_sq[warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < WARPS ? warp_sums[lane] : 0.0f;
        float block_sum_sq = lane < WARPS ? warp_sums_sq[lane] : 0.0f;
        block_sum = warp_sum(block_sum);
        block_sum_sq = warp_sum(block_sum_sq);

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(n);
            float variance =
                block_sum_sq / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            mean_shared = mean;
            inv_std_shared = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    for (int64_t i = tid; i < n; i += THREADS) {
        const float normalized =
            (row_cache[i] - mean_shared) * inv_std_shared;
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
    TORCH_CHECK(gamma.device() == x.device() && beta.device() == x.device(),
                "LayerNorm parameters must be on the input device");
    TORCH_CHECK(gamma.scalar_type() == at::kFloat &&
                    beta.scalar_type() == at::kFloat,
                "LayerNorm parameters must be float32");
    TORCH_CHECK(gamma.is_contiguous() && beta.is_contiguous(),
                "LayerNorm parameters must be contiguous");

    const int64_t n = gamma.numel();
    TORCH_CHECK(n > 0 && beta.numel() == n && x.numel() % n == 0,
                "invalid normalized size or parameter sizes");

    const int64_t rows = x.numel() / n;
    TORCH_CHECK(rows > 0, "input must contain at least one row");

    c10::cuda::CUDAGuard device_guard(x.device());

    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    const size_t shared_bytes = static_cast<size_t>(n) * sizeof(float);
    TORCH_CHECK(
        shared_bytes <= static_cast<size_t>(prop.sharedMemPerBlockOptin),
        "normalized row does not fit in opt-in per-block shared memory");

    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fused_layer_norm_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));

    auto y = torch::empty_like(x);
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
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}
"""


_LAYER_NORM_EXT = load_inline(
    name="fused_shared_layer_norm_ext",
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
