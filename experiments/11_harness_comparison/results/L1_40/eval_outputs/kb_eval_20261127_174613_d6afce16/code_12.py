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
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kBlockSize = 256;
constexpr int kNumWarps = kBlockSize / 32;
constexpr int kSharedCacheElements = 32768;

__device__ __forceinline__ void reduce_pair(
    float& sum,
    float& sq_sum,
    float* warp_sums,
    float* warp_sq_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = 0xffffffffu;

    for (int offset = 16; offset > 0; offset >>= 1) {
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

        for (int offset = 16; offset > 0; offset >>= 1) {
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

__global__ void row_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    int cache_len,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    extern __shared__ float row_cache[];
    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];

    float sum = 0.0f;
    float sq_sum = 0.0f;

    // Load the row once, retaining a prefix in shared memory for normalization.
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        if (i < cache_len) {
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
        const float value = i < cache_len ? row_cache[i] : x[base + i];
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
    const int cache_len = n < kSharedCacheElements ? n : kSharedCacheElements;
    const size_t shared_bytes = static_cast<size_t>(cache_len) * sizeof(float);

    auto output = torch::empty_like(x);

    C10_CUDA_CHECK(cudaFuncSetAttribute(
        row_layer_norm_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedCacheElements * static_cast<int>(sizeof(float))));

    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    row_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        cache_len,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="row_cached_layer_norm_cuda",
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
