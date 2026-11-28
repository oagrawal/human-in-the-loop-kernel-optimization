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
constexpr int kNumWarps = kBlockSize / 32;
constexpr int kMaxCachedElements = 32768;
constexpr int kReductionFloats = 2 * kNumWarps + 2;

__device__ __forceinline__ void reduce_pair(
    float& sum,
    float& sq_sum,
    float* reduction_shared) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned mask = 0xffffffffu;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
    }

    if (lane == 0) {
        reduction_shared[warp] = sum;
        reduction_shared[kNumWarps + warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float warp_sum = lane < kNumWarps ? reduction_shared[lane] : 0.0f;
        float warp_sq_sum =
            lane < kNumWarps ? reduction_shared[kNumWarps + lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(mask, warp_sum, offset);
            warp_sq_sum += __shfl_down_sync(mask, warp_sq_sum, offset);
        }

        if (lane == 0) {
            reduction_shared[2 * kNumWarps] = warp_sum;
            reduction_shared[2 * kNumWarps + 1] = warp_sq_sum;
        }
    }
    __syncthreads();

    sum = reduction_shared[2 * kNumWarps];
    sq_sum = reduction_shared[2 * kNumWarps + 1];
}

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int n,
    float eps) {
    extern __shared__ float shared[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int cached_elements = n <= kMaxCachedElements ? n : 0;
    float* cached_row = shared;
    float* reduction_shared = shared + cached_elements;
    const int base = row * n;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        const float value = x[base + i];
        if (cached_elements != 0) {
            cached_row[i] = value;
        }
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    reduce_pair(sum, sq_sum, reduction_shared);

    if (tid == 0) {
        const float mean = sum / static_cast<float>(n);
        float variance = sq_sum / static_cast<float>(n) - mean * mean;
        variance = fmaxf(variance, 0.0f);
        reduction_shared[2 * kNumWarps] = mean;
        reduction_shared[2 * kNumWarps + 1] = rsqrtf(variance + eps);
    }
    __syncthreads();

    const float mean = reduction_shared[2 * kNumWarps];
    const float inv_std = reduction_shared[2 * kNumWarps + 1];

    for (int i = tid; i < n; i += blockDim.x) {
        const float value =
            cached_elements != 0 ? cached_row[i] : x[base + i];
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
    const int cached_elements = n <= kMaxCachedElements ? n : 0;
    const size_t shared_bytes =
        static_cast<size_t>(cached_elements + kReductionFloats) * sizeof(float);

    auto output = torch::empty_like(x);

    const cudaError_t attr_err = cudaFuncSetAttribute(
        fused_layer_norm_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes));
    TORCH_CHECK(
        attr_err == cudaSuccess,
        "Failed to configure dynamic shared memory: ",
        cudaGetErrorString(attr_err));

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
    name="layer_norm_row_staging_cuda",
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
