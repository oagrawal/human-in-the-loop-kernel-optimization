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

constexpr int kBlockSize = 512;
constexpr int kNumWarps = kBlockSize / 32;

__device__ __forceinline__ void merge_welford(
    float& mean_a, float& m2_a, int& count_a,
    float mean_b, float m2_b, int count_b) {
    if (count_b == 0) return;
    if (count_a == 0) {
        mean_a = mean_b;
        m2_a = m2_b;
        count_a = count_b;
        return;
    }

    const int total = count_a + count_b;
    const float delta = mean_b - mean_a;
    m2_a += m2_b + delta * delta *
        ((float)count_a * (float)count_b / (float)total);
    mean_a += delta * ((float)count_b / (float)total);
    count_a = total;
}

__global__ void layer_norm_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = row * n;

    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;

    // Each thread accumulates Welford statistics for its strided elements.
    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        ++count;
        const float delta = value - mean;
        mean += delta / (float)count;
        const float delta2 = value - mean;
        m2 += delta * delta2;
    }

    // Reduce within each warp using Welford merges.
    constexpr unsigned int kFullWarpMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_mean = __shfl_down_sync(kFullWarpMask, mean, offset);
        const float other_m2 = __shfl_down_sync(kFullWarpMask, m2, offset);
        const int other_count = __shfl_down_sync(kFullWarpMask, count, offset);
        if (lane < offset) {
            merge_welford(mean, m2, count, other_mean, other_m2, other_count);
        }
    }

    __shared__ float shared_mean[kNumWarps];
    __shared__ float shared_m2[kNumWarps];
    __shared__ int shared_count[kNumWarps];

    if (lane == 0) {
        shared_mean[warp] = mean;
        shared_m2[warp] = m2;
        shared_count[warp] = count;
    }
    __syncthreads();

    // The first warp combines the per-warp statistics.
    if (warp == 0) {
        if (lane < kNumWarps) {
            mean = shared_mean[lane];
            m2 = shared_m2[lane];
            count = shared_count[lane];
        } else {
            mean = 0.0f;
            m2 = 0.0f;
            count = 0;
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_mean = __shfl_down_sync(kFullWarpMask, mean, offset);
            const float other_m2 = __shfl_down_sync(kFullWarpMask, m2, offset);
            const int other_count = __shfl_down_sync(kFullWarpMask, count, offset);
            if (lane < offset) {
                merge_welford(mean, m2, count, other_mean, other_m2, other_count);
            }
        }

        if (lane == 0) {
            shared_mean[0] = mean;
            shared_m2[0] = m2;
        }
    }
    __syncthreads();

    const float row_mean = shared_mean[0];
    const float inv_std = rsqrtf(shared_m2[0] / (float)n + eps);

    for (int i = tid; i < n; i += blockDim.x) {
        const float normalized = (x[base + i] - row_mean) * inv_std;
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

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    layer_norm_rows_kernel<<<rows, kBlockSize, 0, stream>>>(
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
