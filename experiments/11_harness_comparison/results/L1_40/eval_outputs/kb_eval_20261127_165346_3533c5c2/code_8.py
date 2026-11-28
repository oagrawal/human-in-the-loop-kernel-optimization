import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_layer_norm_cpp = r"""
torch::Tensor layer_norm_fused_cuda(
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
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void fused_layer_norm_kernel(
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

    float sum = 0.0f;
    float sq_sum = 0.0f;

    // Vectorize rows whose length preserves float4 alignment.
    if ((n & 3) == 0) {
        const int n_vec = n / 4;
        const float4* x_vec = reinterpret_cast<const float4*>(x + base);

        for (int i = tid; i < n_vec; i += blockDim.x) {
            const float4 v = x_vec[i];
            sum += v.x + v.y + v.z + v.w;
            sq_sum = fmaf(v.x, v.x, sq_sum);
            sq_sum = fmaf(v.y, v.y, sq_sum);
            sq_sum = fmaf(v.z, v.z, sq_sum);
            sq_sum = fmaf(v.w, v.w, sq_sum);
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            const float v = x[base + i];
            sum += v;
            sq_sum = fmaf(v, v, sq_sum);
        }
    }

    __shared__ float warp_sums[kWarpsPerBlock];
    __shared__ float warp_sq_sums[kWarpsPerBlock];
    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    sum = warp_sum(sum);
    sq_sum = warp_sum(sq_sum);

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kWarpsPerBlock ? warp_sums[lane] : 0.0f;
        float block_sq_sum =
            lane < kWarpsPerBlock ? warp_sq_sums[lane] : 0.0f;

        block_sum = warp_sum(block_sum);
        block_sq_sum = warp_sum(block_sq_sum);

        if (lane == 0) {
            const float mean = block_sum / static_cast<float>(n);
            float variance =
                block_sq_sum / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            shared_mean = mean;
            shared_inv_std = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    const float mean = shared_mean;
    const float inv_std = shared_inv_std;

    // Reread the row and write its affine-normalized values.
    if ((n & 3) == 0) {
        const int n_vec = n / 4;
        const float4* x_vec = reinterpret_cast<const float4*>(x + base);
        const float4* w_vec = reinterpret_cast<const float4*>(weight);
        const float4* b_vec = reinterpret_cast<const float4*>(bias);
        float4* out_vec = reinterpret_cast<float4*>(output + base);

        for (int i = tid; i < n_vec; i += blockDim.x) {
            const float4 v = x_vec[i];
            const float4 w = w_vec[i];
            const float4 b = b_vec[i];

            out_vec[i] = make_float4(
                ((v.x - mean) * inv_std) * w.x + b.x,
                ((v.y - mean) * inv_std) * w.y + b.y,
                ((v.z - mean) * inv_std) * w.z + b.z,
                ((v.w - mean) * inv_std) * w.w + b.w);
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            const float normalized = (x[base + i] - mean) * inv_std;
            output[base + i] = normalized * weight[i] + bias[i];
        }
    }
}

torch::Tensor layer_norm_fused_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(weight.numel());
    const int rows = static_cast<int>(x.numel() / n);
    auto output = torch::empty_like(x);

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    fused_layer_norm_kernel<<<rows, kBlockSize, 0, stream>>>(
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
    functions=["layer_norm_fused_cuda"],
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
        return _layer_norm_module.layer_norm_fused_cuda(
            x, weight, bias, self.ln.eps
        )
