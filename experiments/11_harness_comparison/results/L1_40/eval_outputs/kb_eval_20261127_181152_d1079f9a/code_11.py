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

__global__ void layer_norm_fused_shared_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float staged_row[];

    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = row * n;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    // Stage the row in shared memory while accumulating its statistics.
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        staged_row[i] = value;
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    // Reduce each warp's partial statistics.
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
        sq_sum += __shfl_down_sync(0xffffffffu, sq_sum, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    // Reduce the warp partials in warp 0.
    if (warp == 0) {
        float block_sum = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        float block_sq_sum = lane < kNumWarps ? warp_sq_sums[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
            block_sq_sum += __shfl_down_sync(0xffffffffu, block_sq_sum, offset);
        }

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(n);
            float variance =
                block_sq_sum / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);

            mean_shared = mean;
            inv_std_shared = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    // Normalize directly from the staged row.
    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized =
            (staged_row[i] - mean_shared) * inv_std_shared;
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
    const size_t shared_bytes = static_cast<size_t>(n) * sizeof(float);

    auto output = torch::empty_like(x);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    // Larger dynamic shared-memory allocations require opting in.
    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            layer_norm_fused_shared_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    layer_norm_fused_shared_kernel<<<
        rows, kBlockSize, shared_bytes, stream>>>(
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
    name="layer_norm_fused_shared_cuda",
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
