import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps);
"""


_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

constexpr int kBlockSize = 1024;
constexpr int kWarpSize = 32;
constexpr int kWarps = kBlockSize / kWarpSize;

// 160,000 bytes of dynamic shared memory, within the A100 opt-in limit.
constexpr int kSharedElements = 40000;
constexpr int kSharedBytes = kSharedElements * sizeof(float);

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void row_fused_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int base = row * n;

    extern __shared__ float staged_x[];
    const bool stage_row = n <= kSharedElements;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        if (stage_row) {
            staged_x[i] = value;
        }
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    __shared__ float warp_sums[kWarps];
    __shared__ float warp_sq_sums[kWarps];
    __shared__ float row_mean;
    __shared__ float row_inv_std;

    sum = warp_sum(sum);
    sq_sum = warp_sum(sq_sum);

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kWarps ? warp_sums[lane] : 0.0f;
        float block_sq_sum = lane < kWarps ? warp_sq_sums[lane] : 0.0f;
        block_sum = warp_sum(block_sum);
        block_sq_sum = warp_sum(block_sq_sum);

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(n);
            float variance =
                block_sq_sum / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            row_mean = mean;
            row_inv_std = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    const float mean = row_mean;
    const float inv_std = row_inv_std;

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = stage_row ? staged_x[i] : x[base + i];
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
    auto output = torch::empty_like(x);

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const size_t shared_bytes =
        n <= kSharedElements ? static_cast<size_t>(n) * sizeof(float) : 0;

    if (n <= kSharedElements) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            row_fused_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kSharedBytes));
    }

    row_fused_kernel<<<rows, kBlockSize, shared_bytes, stream>>>(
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
    name="row_staged_layer_norm_cuda",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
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
