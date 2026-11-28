import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
#include <torch/extension.h>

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
constexpr int kNumWarps = kBlockSize / 32;

__device__ __forceinline__ void reduce_sum_pair(
    float& sum,
    float& sq_sum,
    float* shared_sum,
    float* shared_sq_sum) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
        sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, offset);
    }

    if (lane == 0) {
        shared_sum[warp] = sum;
        shared_sq_sum[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float warp_sum = lane < kNumWarps ? shared_sum[lane] : 0.0f;
        float warp_sq_sum = lane < kNumWarps ? shared_sq_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(0xffffffffu, warp_sum, offset);
            warp_sq_sum += __shfl_down_sync(0xffffffffu, warp_sq_sum, offset);
        }

        if (lane == 0) {
            shared_sum[kNumWarps] = warp_sum;
            shared_sq_sum[kNumWarps] = warp_sq_sum;
        }
    }
    __syncthreads();

    sum = shared_sum[kNumWarps];
    sq_sum = shared_sq_sum[kNumWarps];
}

__global__ void fused_layer_norm_row_kernel(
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

    extern __shared__ float cached_x[];
    __shared__ float shared_sum[kNumWarps + 1];
    __shared__ float shared_sq_sum[kNumWarps + 1];

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (cache_row) {
        for (int i = tid; i < n; i += blockDim.x) {
            const float value = x[base + i];
            cached_x[i] = value;
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            const float value = x[base + i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    }

    reduce_sum_pair(sum, sq_sum, shared_sum, shared_sq_sum);

    const float mean = sum / static_cast<float>(n);
    float variance = sq_sum / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = cache_row ? cached_x[i] : x[base + i];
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
    auto output = torch::empty_like(x);

    int max_optin_shared = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_optin_shared,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        x.get_device()));

    // Leave room for the kernel's small statically allocated reduction buffers.
    const int max_dynamic_shared =
        max_optin_shared > 2048 ? max_optin_shared - 2048 : 0;
    const size_t row_shared_bytes = static_cast<size_t>(n) * sizeof(float);
    const bool cache_row =
        row_shared_bytes <= static_cast<size_t>(max_dynamic_shared);

    size_t dynamic_shared_bytes = 0;
    if (cache_row) {
        dynamic_shared_bytes = row_shared_bytes;
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_row_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dynamic_shared_bytes)));
    }

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_layer_norm_row_kernel<<<
        rows, kBlockSize, dynamic_shared_bytes, stream>>>(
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
    name="fused_row_layer_norm_cuda",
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
