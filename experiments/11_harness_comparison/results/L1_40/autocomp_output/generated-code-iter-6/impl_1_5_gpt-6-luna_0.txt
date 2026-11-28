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
#include <cooperative_groups.h>
#include <algorithm>

namespace cg = cooperative_groups;

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void combined_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    float* __restrict__ output,
    int n,
    int n_tiles,
    int total_tiles,
    float eps) {
    const int tid = threadIdx.x;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    __shared__ float warp_sums[kWarpsPerBlock];
    __shared__ float warp_sq_sums[kWarpsPerBlock];
    __shared__ float shared_mean;
    __shared__ float shared_inv_std;

    // Phase 1: compute and store statistics for every tile.
    for (int row_tile = blockIdx.x;
         row_tile < total_tiles;
         row_tile += gridDim.x) {
        const int row = row_tile / n_tiles;
        const int tile = row_tile - row * n_tiles;
        const int tile_start = tile * kTileSize;
        const int remaining = n - tile_start;
        const int tile_len = remaining < kTileSize ? remaining : kTileSize;
        const int base = row * n + tile_start;

        int prefix = (4 - (base & 3)) & 3;
        if (prefix > tile_len) {
            prefix = tile_len;
        }

        float sum = 0.0f;
        float sq_sum = 0.0f;

        for (int i = tid; i < prefix; i += blockDim.x) {
            const float value = x[base + i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }

        const int vector_count = (tile_len - prefix) / 4;
        for (int v_base = tid; v_base < vector_count; v_base += blockDim.x * 4) {
            #pragma unroll 4
            for (int u = 0; u < 4; ++u) {
                const int v = v_base + u * blockDim.x;
                if (v < vector_count) {
                    const int i = prefix + 4 * v;
                    const float4 values =
                        *reinterpret_cast<const float4*>(x + base + i);

                    sum += values.x + values.y + values.z + values.w;
                    sq_sum = fmaf(values.x, values.x, sq_sum);
                    sq_sum = fmaf(values.y, values.y, sq_sum);
                    sq_sum = fmaf(values.z, values.z, sq_sum);
                    sq_sum = fmaf(values.w, values.w, sq_sum);
                }
            }
        }

        const int tail_start = prefix + vector_count * 4;
        for (int i = tail_start + tid; i < tile_len; i += blockDim.x) {
            const float value = x[base + i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }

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
                const int stats_index = row * n_tiles + tile;
                partial_sum[stats_index] = block_sum;
                partial_sq_sum[stats_index] = block_sq_sum;
            }
        }
    }

    // All partial statistics must be visible before normalization begins.
    cg::this_grid().sync();

    // Phase 2: reduce each row's tile statistics and normalize its tiles.
    for (int row_tile = blockIdx.x;
         row_tile < total_tiles;
         row_tile += gridDim.x) {
        const int row = row_tile / n_tiles;
        const int tile = row_tile - row * n_tiles;

        float sum = 0.0f;
        float sq_sum = 0.0f;
        for (int p = tid; p < n_tiles; p += blockDim.x) {
            const int stats_index = row * n_tiles + p;
            sum += partial_sum[stats_index];
            sq_sum += partial_sq_sum[stats_index];
        }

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

        const int tile_start = tile * kTileSize;
        const int remaining = n - tile_start;
        const int tile_len = remaining < kTileSize ? remaining : kTileSize;
        const int base = row * n + tile_start;

        int prefix = (4 - (base & 3)) & 3;
        if (prefix > tile_len) {
            prefix = tile_len;
        }

        for (int i = tid; i < prefix; i += blockDim.x) {
            const float normalized = (x[base + i] - mean) * inv_std;
            const int param_index = tile_start + i;
            output[base + i] =
                normalized * weight[param_index] + bias[param_index];
        }

        const int vector_count = (tile_len - prefix) / 4;
        for (int v_base = tid; v_base < vector_count; v_base += blockDim.x * 4) {
            #pragma unroll 4
            for (int u = 0; u < 4; ++u) {
                const int v = v_base + u * blockDim.x;
                if (v < vector_count) {
                    const int i = prefix + 4 * v;
                    const float4 xv =
                        *reinterpret_cast<const float4*>(x + base + i);
                    const float4 normalized = {
                        (xv.x - mean) * inv_std,
                        (xv.y - mean) * inv_std,
                        (xv.z - mean) * inv_std,
                        (xv.w - mean) * inv_std
                    };

                    float4 result;
                    const int param_index = tile_start + i;

                    if (prefix == 0) {
                        const float4 w =
                            *reinterpret_cast<const float4*>(weight + param_index);
                        const float4 b =
                            *reinterpret_cast<const float4*>(bias + param_index);
                        result = {
                            normalized.x * w.x + b.x,
                            normalized.y * w.y + b.y,
                            normalized.z * w.z + b.z,
                            normalized.w * w.w + b.w
                        };
                    } else {
                        result = {
                            normalized.x * weight[param_index] + bias[param_index],
                            normalized.y * weight[param_index + 1] + bias[param_index + 1],
                            normalized.z * weight[param_index + 2] + bias[param_index + 2],
                            normalized.w * weight[param_index + 3] + bias[param_index + 3]
                        };
                    }

                    *reinterpret_cast<float4*>(output + base + i) = result;
                }
            }
        }

        const int tail_start = prefix + vector_count * 4;
        for (int i = tail_start + tid; i < tile_len; i += blockDim.x) {
            const float normalized = (x[base + i] - mean) * inv_std;
            const int param_index = tile_start + i;
            output[base + i] =
                normalized * weight[param_index] + bias[param_index];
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
    const int total_tiles = rows * n_tiles;

    auto output = torch::empty_like(x);
    auto partial_sum = torch::empty({rows, n_tiles}, x.options());
    auto partial_sq_sum = torch::empty({rows, n_tiles}, x.options());

    int device = x.get_device();
    cudaDeviceProp properties;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    int active_blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm, combined_layer_norm_kernel, kBlockSize, 0));

    const int max_resident_blocks =
        active_blocks_per_sm * properties.multiProcessorCount;
    const int grid_blocks = std::min(total_tiles, max_resident_blocks);

    const float* x_ptr = x.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* partial_sum_ptr = partial_sum.data_ptr<float>();
    float* partial_sq_sum_ptr = partial_sq_sum.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();
    int n_arg = n;
    int n_tiles_arg = n_tiles;
    int total_tiles_arg = total_tiles;
    float eps_arg = static_cast<float>(eps);

    void* kernel_args[] = {
        &x_ptr,
        &weight_ptr,
        &bias_ptr,
        &partial_sum_ptr,
        &partial_sq_sum_ptr,
        &output_ptr,
        &n_arg,
        &n_tiles_arg,
        &total_tiles_arg,
        &eps_arg
    };

    const auto stream = at::cuda::getCurrentCUDAStream(device);
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(combined_layer_norm_kernel),
        dim3(grid_blocks),
        dim3(kBlockSize),
        kernel_args,
        0,
        stream));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="cooperative_large_row_layer_norm_cuda",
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
