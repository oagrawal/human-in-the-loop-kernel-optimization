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
constexpr int kNumWarps = kBlockSize / 32;
constexpr int kCachedWidth = 32768;
constexpr int kCachedSharedBytes =
    (kCachedWidth + 2 * kNumWarps) * sizeof(float);

__global__ void row_resident_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps,
    bool cache_row) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = row * n;

    extern __shared__ float shared[];
    float* cached_x = shared;
    float* warp_sums = shared + (cache_row ? n : 0);
    float* warp_sq_sums = warp_sums + kNumWarps;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float v = x[base + i];
        if (cache_row) {
            cached_x[i] = v;
        }
        sum += v;
        sq_sum = fmaf(v, v, sq_sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
        sq_sum += __shfl_down_sync(0xffffffff, sq_sum, offset);
    }

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sum = 0.0f;
        float total_sq_sum = 0.0f;
        for (int w = 0; w < kNumWarps; ++w) {
            total_sum += warp_sums[w];
            total_sq_sum += warp_sq_sums[w];
        }
        warp_sums[0] = total_sum;
        warp_sq_sums[0] = total_sq_sum;
    }
    __syncthreads();

    const float mean = warp_sums[0] / static_cast<float>(n);
    float variance =
        warp_sq_sums[0] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float v = cache_row ? cached_x[i] : x[base + i];
        const float normalized = (v - mean) * inv_std;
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
    const bool cache_row = n <= kCachedWidth;
    const size_t shared_bytes = cache_row
        ? static_cast<size_t>(n + 2 * kNumWarps) * sizeof(float)
        : static_cast<size_t>(2 * kNumWarps) * sizeof(float);

    static std::once_flag shared_memory_configured;
    std::call_once(shared_memory_configured, []() {
        const cudaError_t err = cudaFuncSetAttribute(
            row_resident_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kCachedSharedBytes);
        TORCH_CHECK(
            err == cudaSuccess,
            "Unable to configure layer-norm shared memory: ",
            cudaGetErrorString(err));
    });

    auto output = torch::empty_like(x);
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());

    row_resident_layer_norm_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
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
    name="row_resident_layer_norm_cuda",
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
