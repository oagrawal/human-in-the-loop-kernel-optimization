import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
#include <torch/extension.h>

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias);
"""

_layer_norm_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N,
    bool use_shared_cache)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_base = row * N;
    const int tid = threadIdx.x;

    extern __shared__ float row_cache[];
    __shared__ float warp_sums[kWarps];
    __shared__ float warp_sums_sq[kWarps];
    __shared__ float stats[2];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    if ((N & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + row_base);
        const int64_t n4 = N / 4;

        for (int64_t i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const int64_t j = i * 4;

            if (use_shared_cache) {
                row_cache[j] = v.x;
                row_cache[j + 1] = v.y;
                row_cache[j + 2] = v.z;
                row_cache[j + 3] = v.w;
            } else {
                reinterpret_cast<float4*>(out + row_base)[i] = v;
            }

            sum += v.x + v.y + v.z + v.w;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t i = tid; i < N; i += blockDim.x) {
            const float v = x[row_base + i];
            if (use_shared_cache) {
                row_cache[i] = v;
            } else {
                out[row_base + i] = v;
            }
            sum += v;
            sum_sq += v * v;
        }
    }

    // Reduce the per-thread statistics first within each warp, then across warps.
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sums_sq[warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0) {
        float s = lane < kWarps ? warp_sums[lane] : 0.0f;
        float q = lane < kWarps ? warp_sums_sq[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, offset);
            q += __shfl_down_sync(0xffffffff, q, offset);
        }
        if (lane == 0) {
            const float mean = s / static_cast<float>(N);
            float variance = q / static_cast<float>(N) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            stats[0] = mean;
            stats[1] = rsqrtf(variance + 1.0e-5f);
        }
    }
    __syncthreads();

    const float mean = stats[0];
    const float inv_std = stats[1];

    if ((N & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* out4 = reinterpret_cast<float4*>(out + row_base);
        const int64_t n4 = N / 4;

        for (int64_t i = tid; i < n4; i += blockDim.x) {
            const int64_t j = i * 4;
            float4 v;
            if (use_shared_cache) {
                v.x = row_cache[j];
                v.y = row_cache[j + 1];
                v.z = row_cache[j + 2];
                v.w = row_cache[j + 3];
            } else {
                v = reinterpret_cast<const float4*>(out + row_base)[i];
            }

            const float4 w = w4[i];
            const float4 b = b4[i];
            float4 o;
            o.x = (v.x - mean) * inv_std * w.x + b.x;
            o.y = (v.y - mean) * inv_std * w.y + b.y;
            o.z = (v.z - mean) * inv_std * w.z + b.z;
            o.w = (v.w - mean) * inv_std * w.w + b.w;
            out4[i] = o;
        }
    } else {
        for (int64_t i = tid; i < N; i += blockDim.x) {
            const float v = use_shared_cache ? row_cache[i] : out[row_base + i];
            out[row_base + i] =
                (v - mean) * inv_std * weight[i] + bias[i];
        }
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias)
{
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be FP32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be FP32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be FP32");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(weight.is_contiguous() && bias.is_contiguous(),
                "weight and bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t N = weight.numel();
    TORCH_CHECK(N > 0 && x.numel() % N == 0,
                "input size must be divisible by normalized size");

    const int64_t rows = x.numel() / N;
    auto out = torch::empty(x.sizes(), x.options().requires_grad(false));
    if (rows == 0) {
        return out;
    }

    TORCH_CHECK(rows <= 2147483647LL, "too many rows for a single grid dimension");

    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, x.get_device()));

    const size_t shared_bytes = static_cast<size_t>(N) * sizeof(float);
    const size_t shared_limit =
        prop.sharedMemPerBlockOptin > 1024
            ? static_cast<size_t>(prop.sharedMemPerBlockOptin - 1024)
            : 0;
    const bool use_shared_cache = shared_bytes <= shared_limit;

    if (use_shared_cache &&
        shared_bytes > static_cast<size_t>(prop.sharedMemPerBlock)) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            fused_layer_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    fused_layer_norm_kernel<<<
        static_cast<unsigned int>(rows),
        kThreads,
        use_shared_cache ? shared_bytes : 0,
        stream>>>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            N,
            use_shared_cache);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_layer_norm_ext = load_inline(
    name="fused_cached_layer_norm",
    cpp_sources=_layer_norm_cpp,
    cuda_sources=_layer_norm_cuda_src,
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
        return _layer_norm_ext.layer_norm_cuda(
            x.contiguous(),
            self.ln.weight,
            self.ln.bias,
        )
