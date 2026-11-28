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
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kBlockSize = 256;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps,
    bool retain_row) {
    extern __shared__ float shared[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    // Retain the row in shared memory when it fits. The remaining shared
    // storage is used for the two block reductions.
    float* row_data = shared;
    float* sums = retain_row ? shared + n : shared;
    float* sq_sums = sums + blockDim.x;

    float local_sum = 0.0f;
    float local_sq_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        if (retain_row) {
            row_data[i] = value;
        }
        local_sum += value;
        local_sq_sum = fmaf(value, value, local_sq_sum);
    }

    sums[tid] = local_sum;
    sq_sums[tid] = local_sq_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            sq_sums[tid] += sq_sums[tid + stride];
        }
        __syncthreads();
    }

    const float mean = sums[0] / static_cast<float>(n);
    float variance = sq_sums[0] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = retain_row ? row_data[i] : x[base + i];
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
    const size_t reduction_bytes =
        2 * kBlockSize * sizeof(float);

    int max_shared = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_shared,
        cudaDevAttrMaxSharedMemoryPerBlockOptin,
        x.get_device()));

    const size_t retained_bytes =
        static_cast<size_t>(n) * sizeof(float) + reduction_bytes;
    const bool retain_row = retained_bytes <= static_cast<size_t>(max_shared);
    const size_t shared_bytes =
        retain_row ? retained_bytes : reduction_bytes;

    if (shared_bytes > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    auto output = torch::empty_like(x);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    fused_layer_norm_kernel<<<
        rows, kBlockSize, shared_bytes, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        static_cast<float>(eps),
        retain_row);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="fused_layer_norm_retained_row_cuda",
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
