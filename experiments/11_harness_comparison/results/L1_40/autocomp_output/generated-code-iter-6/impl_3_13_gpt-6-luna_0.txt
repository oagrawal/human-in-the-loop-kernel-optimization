import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);
"""

_layer_norm_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr int kBlockSize = 256;
constexpr int kNumWarps = kBlockSize / 32;

__global__ void fused_shared_row_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float row_cache[];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    const size_t base = static_cast<size_t>(row) * n;

    // Load the row once from global memory and retain it for normalization.
    for (int i = tid; i < n; i += blockDim.x) {
        row_cache[i] = x[base + i];
    }
    __syncthreads();

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = row_cache[i];
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    // Reduce within each warp.
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
        sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, offset);
    }

    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];
    __shared__ float row_stats[2];

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    // Reduce the eight warp partials in warp 0.
    if (warp == 0) {
        float block_sum = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        float block_sq_sum = lane < kNumWarps ? warp_sq_sums[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
            block_sq_sum += __shfl_down_sync(0xffffffffu, block_sq_sum, offset);
        }

        if (lane == 0) {
            row_stats[0] = block_sum;
            row_stats[1] = block_sq_sum;
        }
    }
    __syncthreads();

    const float mean = row_stats[0] / static_cast<float>(n);
    float variance = row_stats[1] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized = (row_cache[i] - mean) * inv_std;
        output[base + i] = normalized * weight[i] + bias[i];
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(weight.numel());
    const int rows = static_cast<int>(x.numel() / n);
    TORCH_CHECK(n > 0 && n <= 32768, "normalized width must be in [1, 32768]");

    auto output = torch::empty_like(x);
    const size_t shared_bytes = static_cast<size_t>(n) * sizeof(float);

    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fused_shared_row_layer_norm_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_shared_row_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="fused_shared_row_layer_norm_cuda",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda,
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
        x = x.contiguous()
        weight = self.ln.weight.contiguous()
        bias = self.ln.bias.contiguous()
        return _layer_norm_module.layer_norm_cuda(
            x, weight, bias, self.ln.eps
        )
