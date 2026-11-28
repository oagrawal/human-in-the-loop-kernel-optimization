import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
torch::Tensor fused_layer_norm_cuda(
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

__device__ __forceinline__ void reduce_block_pair(
    float& sum,
    float& sq_sum,
    float* scratch) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned mask = 0xffffffffu;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
    }

    if (lane == 0) {
        scratch[warp] = sum;
        scratch[kNumWarps + warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float warp_sum = lane < kNumWarps ? scratch[lane] : 0.0f;
        float warp_sq_sum =
            lane < kNumWarps ? scratch[kNumWarps + lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(mask, warp_sum, offset);
            warp_sq_sum += __shfl_down_sync(mask, warp_sq_sum, offset);
        }

        if (lane == 0) {
            scratch[2 * kNumWarps] = warp_sum;
            scratch[2 * kNumWarps + 1] = warp_sq_sum;
        }
    }
    __syncthreads();

    sum = scratch[2 * kNumWarps];
    sq_sum = scratch[2 * kNumWarps + 1];
}

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    int stage_elems,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    extern __shared__ float shared[];
    float* staged = shared;
    float* scratch = shared + stage_elems;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (n <= stage_elems) {
        // Stage the full row so normalization does not reread x from global memory.
        for (int i = tid; i < n; i += blockDim.x) {
            const float value = x[base + i];
            staged[i] = value;
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    } else {
        // For rows larger than available shared memory, accumulate in chunks.
        for (int start = 0; start < n; start += stage_elems) {
            const int len = min(stage_elems, n - start);
            for (int j = tid; j < len; j += blockDim.x) {
                const float value = x[base + start + j];
                sum += value;
                sq_sum = fmaf(value, value, sq_sum);
            }
        }
    }

    reduce_block_pair(sum, sq_sum, scratch);

    const float mean = sum / static_cast<float>(n);
    float variance = sq_sum / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    if (n <= stage_elems) {
        for (int i = tid; i < n; i += blockDim.x) {
            const float normalized = (staged[i] - mean) * inv_std;
            output[base + i] = normalized * weight[i] + bias[i];
        }
    } else {
        // Shared memory is reused for output staging in the large-row case.
        for (int start = 0; start < n; start += stage_elems) {
            const int len = min(stage_elems, n - start);
            for (int j = tid; j < len; j += blockDim.x) {
                staged[j] = x[base + start + j];
            }
            __syncthreads();

            for (int j = tid; j < len; j += blockDim.x) {
                const int i = start + j;
                const float normalized = (staged[j] - mean) * inv_std;
                output[base + i] = normalized * weight[i] + bias[i];
            }
            __syncthreads();
        }
    }
}

torch::Tensor fused_layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(weight.numel());
    const int rows = static_cast<int>(x.numel() / n);
    auto output = torch::empty_like(x);

    int max_shared_bytes = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared_bytes,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        x.get_device()));

    const int scratch_bytes = (2 * kNumWarps + 2) * sizeof(float);
    const int max_stage_elems =
        (max_shared_bytes - scratch_bytes) / static_cast<int>(sizeof(float));
    const int stage_elems = n < max_stage_elems ? n : max_stage_elems;
    const int shared_bytes =
        stage_elems * static_cast<int>(sizeof(float)) + scratch_bytes;

    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_bytes));
    }

    const auto stream_obj = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream_obj.stream()>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        stage_elems,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="fused_large_row_layer_norm_cuda",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda,
    functions=["fused_layer_norm_cuda"],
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
        return _layer_norm_module.fused_layer_norm_cuda(
            x, weight, bias, self.ln.eps
        )
