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

#include <mutex>
#include <unordered_map>

constexpr int kBlockSize = 256;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float shared[];
    float* row_values = shared;
    float* sums = row_values + n;
    float* square_sums = sums + blockDim.x;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    // Load the row once from global memory and retain it in shared memory.
    float local_sum = 0.0f;
    float local_square_sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        row_values[i] = value;
        local_sum += value;
        local_square_sum = fmaf(value, value, local_square_sum);
    }

    sums[tid] = local_sum;
    square_sums[tid] = local_square_sum;
    __syncthreads();

    // Reduce sum and squared sum across the CTA.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
            square_sums[tid] += square_sums[tid + stride];
        }
        __syncthreads();
    }

    const float mean = sums[0] / static_cast<float>(n);
    float variance = square_sums[0] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    // Normalize the retained row and apply the affine parameters.
    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized = (row_values[i] - mean) * inv_std;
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

    if (rows == 0) {
        return output;
    }

    const size_t shared_bytes =
        (static_cast<size_t>(n) + 2 * kBlockSize) * sizeof(float);

    // Set the kernel's opt-in shared-memory limit as needed for this row size.
    static std::mutex attribute_mutex;
    static std::unordered_map<int, int> configured_bytes_by_device;
    {
        std::lock_guard<std::mutex> lock(attribute_mutex);
        int& configured_bytes = configured_bytes_by_device[x.get_device()];
        if (shared_bytes > static_cast<size_t>(configured_bytes)) {
            TORCH_CHECK(
                shared_bytes <= static_cast<size_t>(std::numeric_limits<int>::max()),
                "LayerNorm row requires too much shared memory");
            const int requested_bytes = static_cast<int>(shared_bytes);
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fused_layer_norm_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                requested_bytes));
            configured_bytes = requested_bytes;
        }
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
