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
constexpr int kNumWarps = kBlockSize / 32;

__device__ __forceinline__ void reduce_block_pair(
    float& sum,
    float& sq_sum,
    float* shared_sum,
    float* shared_sq_sum) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned mask = 0xffffffffu;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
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
            warp_sum += __shfl_down_sync(mask, warp_sum, offset);
            warp_sq_sum += __shfl_down_sync(mask, warp_sq_sum, offset);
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

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float staged_x[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t row_offset = static_cast<int64_t>(row) * n;

    // Stage the row once; the same values are used for statistics and output.
    for (int i = tid; i < n; i += blockDim.x) {
        staged_x[i] = x[row_offset + i];
    }
    __syncthreads();

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = staged_x[i];
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    __shared__ float shared_sum[kNumWarps + 1];
    __shared__ float shared_sq_sum[kNumWarps + 1];
    reduce_block_pair(sum, sq_sum, shared_sum, shared_sq_sum);

    const float mean = sum / static_cast<float>(n);
    float variance = sq_sum / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized = (staged_x[i] - mean) * inv_std;
        output[row_offset + i] = normalized * weight[i] + bias[i];
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n64 = weight.numel();
    TORCH_CHECK(n64 > 0 && n64 <= 32768,
                "Fused layer norm supports normalized extents up to 32768");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(),
                "Fused layer norm expects contiguous tensors");

    const int n = static_cast<int>(n64);
    const int64_t rows64 = x.numel() / n;
    TORCH_CHECK(rows64 <= INT_MAX, "Too many rows for fused layer norm");
    const int rows = static_cast<int>(rows64);

    auto output = torch::empty_like(x);
    if (rows == 0) {
        return output;
    }

    const int shared_bytes = n * static_cast<int>(sizeof(float));
    // Opt in to the larger per-block shared-memory allocation for large rows.
    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_bytes));
    }

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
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
