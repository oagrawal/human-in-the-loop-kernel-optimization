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
#include <mutex>

constexpr int kBlockSize = 256;
constexpr int kNumWarps = kBlockSize / 32;
constexpr int kMaxWidth = 32768;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float row_cache[];

    __shared__ float warp_sum[kNumWarps];
    __shared__ float warp_sq_sum[kNumWarps];
    __shared__ float stats[2];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = row * n;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    // Load the row once, retaining it in shared memory for normalization.
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        row_cache[i] = value;
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    const unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
    }

    if (lane == 0) {
        warp_sum[warp] = sum;
        warp_sq_sum[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kNumWarps ? warp_sum[lane] : 0.0f;
        float block_sq_sum = lane < kNumWarps ? warp_sq_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(mask, block_sum, offset);
            block_sq_sum += __shfl_down_sync(mask, block_sq_sum, offset);
        }

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(n);
            float variance =
                block_sq_sum / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            stats[0] = mean;
            stats[1] = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    const float mean = stats[0];
    const float inv_std = stats[1];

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
    TORCH_CHECK(n > 0 && n <= kMaxWidth,
                "Fused LayerNorm supports widths from 1 to 32768.");

    const size_t shared_bytes = static_cast<size_t>(n) * sizeof(float);

    // Opt in to the larger per-block shared-memory allocation needed for wide rows.
    if (shared_bytes > 48 * 1024) {
        static std::once_flag configure_shared_memory;
        std::call_once(configure_shared_memory, []() {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fused_layer_norm_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kMaxWidth * static_cast<int>(sizeof(float))));
        });
    }

    auto output = torch::empty_like(x);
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
    name="fused_layer_norm_single_read_cuda",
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
