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

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;
constexpr int kSharedRowLimit = 32768;

__device__ __forceinline__ void reduce_pair(
    float& sum,
    float& sq_sum,
    float* warp_sums,
    float* warp_sq_sums) {
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    const unsigned mask = 0xffffffffu;

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float s = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        float q = lane < kNumWarps ? warp_sq_sums[lane] : 0.0f;

        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(mask, s, offset);
            q += __shfl_down_sync(mask, q, offset);
        }

        if (lane == 0) {
            warp_sums[0] = s;
            warp_sq_sums[0] = q;
        }
    }
    __syncthreads();

    sum = warp_sums[0];
    sq_sum = warp_sq_sums[0];
}

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps,
    bool cache_row) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    extern __shared__ float row_cache[];
    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        if (cache_row) {
            row_cache[i] = value;
        }
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    reduce_pair(sum, sq_sum, warp_sums, warp_sq_sums);

    const float mean = sum / static_cast<float>(n);
    float variance = sq_sum / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = cache_row ? row_cache[i] : x[base + i];
        const float normalized = (value - mean) * inv_std;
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
    const bool cache_row = n <= kSharedRowLimit;
    const int shared_bytes =
        cache_row ? n * static_cast<int>(sizeof(float)) : 0;

    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_bytes));
    }

    auto output = torch::empty_like(x);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    fused_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        static_cast<float>(eps),
        cache_row);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="fused_large_row_layer_norm_cuda",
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
