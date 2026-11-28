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

constexpr int kBlockSize = 256;
constexpr int kMaxRowSize = 32768;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = row * n;

    extern __shared__ float smem[];
    float* row_values = smem;
    float* sums = row_values + n;
    float* sq_sums = sums + blockDim.x;

    float local_sum = 0.0f;
    float local_sq_sum = 0.0f;

    // Load x once, retaining the row in shared memory for normalization.
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        row_values[i] = value;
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

    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    const int n = static_cast<int>(weight.numel());
    TORCH_CHECK(n > 0 && n <= kMaxRowSize,
                "normalized width must be between 1 and 32768");

    const int rows = static_cast<int>(x.numel() / n);
    const int shared_bytes =
        static_cast<int>((n + 2 * kBlockSize) * sizeof(float));

    auto output = torch::empty_like(x);

    // Enable the dynamic shared-memory size needed for the widest supported row.
    static std::once_flag shared_memory_configured;
    std::call_once(shared_memory_configured, []() {
        constexpr int max_shared_bytes =
            (kMaxRowSize + 2 * kBlockSize) * sizeof(float);
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            max_shared_bytes));
    });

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
    name="shared_row_layer_norm_cuda",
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
