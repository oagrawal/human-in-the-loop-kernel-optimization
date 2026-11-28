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

__global__ void layer_norm_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t row_base = row * N;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float v = x[row_base + i];
        sum += v;
        sum_sq += v * v;
    }

    // Reduce within each warp.
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float warp_sums[kWarps];
    __shared__ float warp_sums_sq[kWarps];
    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sums_sq[warp] = sum_sq;
    }
    __syncthreads();

    // The first warp reduces the per-warp partial sums.
    if (warp == 0) {
        float total = lane < kWarps ? warp_sums[lane] : 0.0f;
        float total_sq = lane < kWarps ? warp_sums_sq[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
            total_sq += __shfl_down_sync(0xffffffff, total_sq, offset);
        }

        if (lane == 0) {
            const float mean = total / static_cast<float>(N);
            float variance = total_sq / static_cast<float>(N) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            shared_mean = mean;
            shared_inv_std = rsqrtf(variance + 1.0e-5f);
        }
    }
    __syncthreads();

    const float mean = shared_mean;
    const float inv_std = shared_inv_std;

    for (int64_t i = tid; i < N; i += blockDim.x) {
        const float value = x[row_base + i];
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
    TORCH_CHECK(bias.numel() == N, "bias size must match weight size");

    const int64_t rows = x.numel() / N;
    TORCH_CHECK(rows > 0, "input must contain at least one row");
    TORCH_CHECK(rows <= 2147483647LL,
                "too many rows for the CUDA grid");

    auto out = torch::empty(x.sizes(), x.options().requires_grad(false));
    const dim3 grid(static_cast<unsigned int>(rows));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    layer_norm_rows_kernel<<<grid, kThreads, 0, stream>>>(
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
    name="custom_fused_large_layer_norm",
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
