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
constexpr int kMaxCachedN = 32768;
constexpr int kReductionSharedBytes = 2 * kBlockSize * sizeof(float);
constexpr int kMaxDynamicSharedBytes =
    kMaxCachedN * sizeof(float) + kReductionSharedBytes;

__global__ void fused_row_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t n,
    int64_t rows,
    float eps,
    bool cache_input) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t row_base = row * n;

    extern __shared__ float shared[];
    float* cached_x = shared;
    float* shared_sum = shared + (cache_input ? n : 0);
    float* shared_sq_sum = shared_sum + blockDim.x;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (cache_input) {
        for (int64_t i = tid; i < n; i += blockDim.x) {
            cached_x[i] = x[row_base + i];
        }
        __syncthreads();

        for (int64_t i = tid; i < n; i += blockDim.x) {
            const float value = cached_x[i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    } else {
        for (int64_t i = tid; i < n; i += blockDim.x) {
            const float value = x[row_base + i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    }

    shared_sum[tid] = sum;
    shared_sq_sum[tid] = sq_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sq_sum[tid] += shared_sq_sum[tid + stride];
        }
        __syncthreads();
    }

    const float mean = shared_sum[0] / static_cast<float>(n);
    float variance = shared_sq_sum[0] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int64_t i = tid; i < n; i += blockDim.x) {
        const float value = cache_input ? cached_x[i] : x[row_base + i];
        const float normalized = (value - mean) * inv_std;
        output[row_base + i] = normalized * weight[i] + bias[i];
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = weight.numel();
    TORCH_CHECK(n > 0, "normalized dimension must be non-empty");
    TORCH_CHECK(x.numel() % n == 0,
                "input size must be divisible by normalized dimension");

    const int64_t rows = x.numel() / n;
    auto output = torch::empty_like(x);
    if (rows == 0) {
        return output;
    }

    const bool cache_input = n <= kMaxCachedN;
    const size_t shared_bytes =
        kReductionSharedBytes +
        (cache_input ? static_cast<size_t>(n) * sizeof(float) : 0);

    if (cache_input) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            fused_row_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kMaxDynamicSharedBytes);
        TORCH_CHECK(
            attr_err == cudaSuccess,
            "Failed to configure dynamic shared memory: ",
            cudaGetErrorString(attr_err));
    }

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_row_layer_norm_kernel<<<
        static_cast<unsigned int>(rows),
        kBlockSize,
        shared_bytes,
        stream>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            n,
            rows,
            static_cast<float>(eps),
            cache_input);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="cached_row_layer_norm_cuda",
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
