import threading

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

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    const int row = blockIdx.x;
    const int base = row * n;
    const int tid = threadIdx.x;

    extern __shared__ float row_data[];

    // Keep the row in shared memory so it is read only once from global memory.
    for (int i = tid; i < n; i += blockDim.x) {
        row_data[i] = x[base + i];
    }
    __syncthreads();

    const float anchor = row_data[0];
    float local_sum = 0.0f;
    float local_sq = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float d = row_data[i] - anchor;
        local_sum += d;
        local_sq += d * d;
    }

    __shared__ float sums[kBlockSize];
    __shared__ float squares[kBlockSize];
    sums[tid] = local_sum;
    squares[tid] = local_sq;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            squares[tid] += squares[tid + stride];
        }
        __syncthreads();
    }

    const float mean_delta = sums[0] / static_cast<float>(n);
    const float mean = anchor + mean_delta;
    const float m2 = fmaxf(squares[0] - sums[0] * mean_delta, 0.0f);
    const float inv_std = rsqrtf(m2 / static_cast<float>(n) + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized = (row_data[i] - mean) * inv_std;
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

    // Configure the kernel's opt-in dynamic shared-memory limit only when
    // a larger row width is first encountered.
    static std::mutex config_mutex;
    static int configured_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(config_mutex);
        if (static_cast<int>(shared_bytes) > configured_bytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fused_layer_norm_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_bytes)));
            configured_bytes = static_cast<int>(shared_bytes);
        }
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
    name="fused_large_row_layer_norm",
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
