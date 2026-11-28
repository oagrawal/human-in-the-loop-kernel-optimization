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
constexpr int kWarps = kThreads / 32;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N)
{
    extern __shared__ float shared[];
    float* staged_x = shared;
    float* warp_sums = shared + N;
    float* warp_sums_sq = shared + N + kWarps;
    float* mean_slot = shared + N + 2 * kWarps;
    float* inv_std_slot = mean_slot + 1;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * N;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Stage the row in shared memory while accumulating its statistics.
    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float value = x[row_base + i];
        staged_x[i] = value;
        sum += value;
        sum_sq += value * value;
    }
    __syncthreads();

    // Reduce each warp's partial statistics.
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sums_sq[warp] = sum_sq;
    }
    __syncthreads();

    // Reduce the warp partials and compute the row statistics.
    if (warp == 0) {
        float block_sum = lane < kWarps ? warp_sums[lane] : 0.0f;
        float block_sum_sq = lane < kWarps ? warp_sums_sq[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffff, block_sum, offset);
            block_sum_sq += __shfl_down_sync(0xffffffff, block_sum_sq, offset);
        }

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(N);
            float variance = block_sum_sq / static_cast<float>(N) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            *mean_slot = mean;
            *inv_std_slot = rsqrtf(variance + 1.0e-5f);
        }
    }
    __syncthreads();

    const float mean = *mean_slot;
    const float inv_std = *inv_std_slot;

    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float value = staged_x[i];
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

    const int64_t rows = x.numel() / N;
    auto out = torch::empty(x.sizes(), x.options().requires_grad(false));
    if (rows == 0) {
        return out;
    }

    TORCH_CHECK(rows <= 2147483647LL, "too many rows for a CUDA grid");

    const int64_t shared_floats = N + 2 * kWarps + 2;
    const int64_t shared_bytes_64 = shared_floats * static_cast<int64_t>(sizeof(float));
    TORCH_CHECK(shared_bytes_64 <= 2147483647LL,
                "normalized row requires too much shared memory");

    int max_shared_bytes = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared_bytes,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        x.get_device()));
    TORCH_CHECK(shared_bytes_64 <= max_shared_bytes,
                "normalized row exceeds the per-CTA shared-memory limit");

    const int shared_bytes = static_cast<int>(shared_bytes_64);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fused_layer_norm_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        shared_bytes));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_layer_norm_kernel<<<static_cast<unsigned int>(rows),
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
    name="fused_row_layer_norm",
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
