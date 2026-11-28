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

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;

// Merge two Welford accumulators.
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

__global__ void partial_stats_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_mean,
    float* __restrict__ partial_m2,
    int n,
    int n_tiles) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;
    const int tile_start = tile * kTileSize;
    const int tile_len = (n - tile_start < kTileSize) ? n - tile_start : kTileSize;

    const int tid = threadIdx.x;
    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;

    const int base = row * n + tile_start;
    for (int i = tid; i < tile_len; i += blockDim.x) {
        const float value = x[base + i];
        ++count;
        const float delta = value - mean;
        mean += delta / (float)count;
        const float delta2 = value - mean;
        m2 += delta * delta2;
    }

    __shared__ float shared_mean[kBlockSize];
    __shared__ float shared_m2[kBlockSize];
    __shared__ int shared_count[kBlockSize];

    shared_mean[tid] = mean;
    shared_m2[tid] = m2;
    shared_count[tid] = count;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_welford(
                shared_mean[tid], shared_m2[tid], shared_count[tid],
                shared_mean[tid + stride], shared_m2[tid + stride],
                shared_count[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int stats_index = row * n_tiles + tile;
        partial_mean[stats_index] = shared_mean[0];
        partial_m2[stats_index] = shared_m2[0];
    }
}

__global__ void normalize_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ partial_mean,
    const float* __restrict__ partial_m2,
    float* __restrict__ output,
    int n,
    int n_tiles,
    float eps) {
    const int row_tile = blockIdx.x;
    const int row = row_tile / n_tiles;
    const int tile = row_tile - row * n_tiles;

    float mean = 0.0f;
    float m2 = 0.0f;
    int count = 0;

    // Combine the row's tile statistics before normalizing this tile.
    for (int p = threadIdx.x; p < n_tiles; p += blockDim.x) {
        const int start = p * kTileSize;
        const int tile_count = (n - start < kTileSize) ? n - start : kTileSize;
        const int stats_index = row * n_tiles + p;
        merge_welford(
            mean, m2, count,
            partial_mean[stats_index], partial_m2[stats_index], tile_count);
    }

    __shared__ float shared_mean[kBlockSize];
    __shared__ float shared_m2[kBlockSize];
    __shared__ int shared_count[kBlockSize];

    const int tid = threadIdx.x;
    shared_mean[tid] = mean;
    shared_m2[tid] = m2;
    shared_count[tid] = count;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_welford(
                shared_mean[tid], shared_m2[tid], shared_count[tid],
                shared_mean[tid + stride], shared_m2[tid + stride],
                shared_count[tid + stride]);
        }
        __syncthreads();
    }

    const float inv_std = rsqrtf(shared_m2[0] / (float)n + eps);
    const int tile_start = tile * kTileSize;
    const int tile_len = (n - tile_start < kTileSize) ? n - tile_start : kTileSize;
    const int base = row * n + tile_start;

    const float* x_tile = x + base;
    const float* weight_tile = weight + tile_start;
    const float* bias_tile = bias + tile_start;
    float* output_tile = output + base;

    // float4 accesses require 16-byte alignment. The common aligned case uses
    // vectorized loads/stores; the scalar path handles misaligned tensor views.
    const bool aligned =
        ((reinterpret_cast<unsigned long long>(x_tile) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<unsigned long long>(weight_tile) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<unsigned long long>(bias_tile) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<unsigned long long>(output_tile) & 15ULL) == 0ULL);

    if (aligned) {
        const int vector_count = tile_len / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x_tile);
        const float4* weight4 = reinterpret_cast<const float4*>(weight_tile);
        const float4* bias4 = reinterpret_cast<const float4*>(bias_tile);
        float4* output4 = reinterpret_cast<float4*>(output_tile);

        for (int v = tid; v < vector_count; v += blockDim.x) {
            const float4 xv = x4[v];
            const float4 wv = weight4[v];
            const float4 bv = bias4[v];

            float4 result;
            result.x = ((xv.x - shared_mean[0]) * inv_std) * wv.x + bv.x;
            result.y = ((xv.y - shared_mean[0]) * inv_std) * wv.y + bv.y;
            result.z = ((xv.z - shared_mean[0]) * inv_std) * wv.z + bv.z;
            result.w = ((xv.w - shared_mean[0]) * inv_std) * wv.w + bv.w;
            output4[v] = result;
        }

        const int tail_start = vector_count * 4;
        for (int i = tail_start + tid; i < tile_len; i += blockDim.x) {
            const float normalized = (x_tile[i] - shared_mean[0]) * inv_std;
            output_tile[i] = normalized * weight_tile[i] + bias_tile[i];
        }
    } else {
        for (int i = tid; i < tile_len; i += blockDim.x) {
            const float normalized = (x_tile[i] - shared_mean[0]) * inv_std;
            output_tile[i] = normalized * weight_tile[i] + bias_tile[i];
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
    auto partial_mean = torch::empty({rows, n_tiles}, x.options());
    auto partial_m2 = torch::empty({rows, n_tiles}, x.options());

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const int grid_size = rows * n_tiles;

    partial_stats_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        partial_mean.data_ptr<float>(),
        partial_m2.data_ptr<float>(),
        n,
        n_tiles);

    normalize_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        partial_mean.data_ptr<float>(),
        partial_m2.data_ptr<float>(),
        output.data_ptr<float>(),
        n,
        n_tiles,
        static_cast<float>(eps));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="large_row_layer_norm_cuda_vec4",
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
