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
#include <stdint.h>

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;

__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    int n,
    int n_tiles) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;
    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int base = row * n + tile_start;
    const int tid = threadIdx.x;
    const float* row_ptr = x + base;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
        const int vec_count = tile_len / 4;
        const float4* vec_ptr = reinterpret_cast<const float4*>(row_ptr);

        for (int v = tid; v < vec_count; v += blockDim.x) {
            const float4 a = vec_ptr[v];
            sum += a.x + a.y + a.z + a.w;
            sq_sum = fmaf(a.x, a.x, sq_sum);
            sq_sum = fmaf(a.y, a.y, sq_sum);
            sq_sum = fmaf(a.z, a.z, sq_sum);
            sq_sum = fmaf(a.w, a.w, sq_sum);
        }

        for (int i = vec_count * 4 + tid; i < tile_len; i += blockDim.x) {
            const float value = row_ptr[i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    } else {
        for (int i = tid; i < tile_len; i += blockDim.x) {
            const float value = row_ptr[i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    }

    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;
    sum = warp_reduce_sum(sum);
    sq_sum = warp_reduce_sum(sq_sum);

    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        float block_sq_sum = lane < kNumWarps ? warp_sq_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        block_sq_sum = warp_reduce_sum(block_sq_sum);

        if (lane == 0) {
            const int stats_index = row * n_tiles + tile;
            partial_sum[stats_index] = block_sum;
            partial_sq_sum[stats_index] = block_sq_sum;
        }
    }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq_sum,
    float* __restrict__ output,
    int n,
    int n_tiles,
    float eps) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int warp = tid / kWarpSize;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int p = tid; p < n_tiles; p += blockDim.x) {
        const int stats_index = row * n_tiles + p;
        sum += partial_sum[stats_index];
        sq_sum += partial_sq_sum[stats_index];
    }

    sum = warp_reduce_sum(sum);
    sq_sum = warp_reduce_sum(sq_sum);

    __shared__ float warp_sums[kNumWarps];
    __shared__ float warp_sq_sums[kNumWarps];
    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    if (lane == 0) {
        warp_sums[warp] = sum;
        warp_sq_sums[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float total_sum = lane < kNumWarps ? warp_sums[lane] : 0.0f;
        float total_sq_sum = lane < kNumWarps ? warp_sq_sums[lane] : 0.0f;
        total_sum = warp_reduce_sum(total_sum);
        total_sq_sum = warp_reduce_sum(total_sq_sum);

        if (lane == 0) {
            const float mean = total_sum / static_cast<float>(n);
            float variance = total_sq_sum / static_cast<float>(n) - mean * mean;
            variance = fmaxf(variance, 0.0f);
            shared_mean = mean;
            shared_inv_std = rsqrtf(variance + eps);
        }
    }
    __syncthreads();

    const float mean = shared_mean;
    const float inv_std = shared_inv_std;

    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int base = row * n + tile_start;

    const float* x_ptr = x + base;
    const float* w_ptr = weight + tile_start;
    const float* b_ptr = bias + tile_start;
    float* out_ptr = output + base;

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x_ptr) |
          reinterpret_cast<uintptr_t>(w_ptr) |
          reinterpret_cast<uintptr_t>(b_ptr) |
          reinterpret_cast<uintptr_t>(out_ptr)) & 15) == 0;

    if (aligned) {
        const int vec_count = tile_len / 4;
        const float4* xv = reinterpret_cast<const float4*>(x_ptr);
        const float4* wv = reinterpret_cast<const float4*>(w_ptr);
        const float4* bv = reinterpret_cast<const float4*>(b_ptr);
        float4* ov = reinterpret_cast<float4*>(out_ptr);

        for (int v = tid; v < vec_count; v += blockDim.x) {
            const float4 a = xv[v];
            const float4 w = wv[v];
            const float4 b = bv[v];

            float4 out;
            out.x = (a.x - mean) * inv_std * w.x + b.x;
            out.y = (a.y - mean) * inv_std * w.y + b.y;
            out.z = (a.z - mean) * inv_std * w.z + b.z;
            out.w = (a.w - mean) * inv_std * w.w + b.w;
            ov[v] = out;
        }

        for (int i = vec_count * 4 + tid; i < tile_len; i += blockDim.x) {
            const float normalized = (x_ptr[i] - mean) * inv_std;
            out_ptr[i] = normalized * w_ptr[i] + b_ptr[i];
        }
    } else {
        for (int i = tid; i < tile_len; i += blockDim.x) {
            const float normalized = (x_ptr[i] - mean) * inv_std;
            out_ptr[i] = normalized * w_ptr[i] + b_ptr[i];
        }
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
    const int n_tiles = (n + kTileSize - 1) / kTileSize;

    auto output = torch::empty_like(x);
    auto partial_sum = torch::empty({rows, n_tiles}, x.options());
    auto partial_sq_sum = torch::empty({rows, n_tiles}, x.options());

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const int grid_size = rows * n_tiles;

    partial_stats_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        partial_sum.data_ptr<float>(),
        partial_sq_sum.data_ptr<float>(),
        n,
        n_tiles);

    normalize_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        partial_sum.data_ptr<float>(),
        partial_sq_sum.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        n_tiles,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="large_row_layer_norm_warp_reduce_cuda",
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
