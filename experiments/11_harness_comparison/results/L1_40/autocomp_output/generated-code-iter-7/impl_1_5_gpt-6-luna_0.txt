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
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cstdint>

namespace cg = cooperative_groups;

constexpr int kBlockSize = 256;
constexpr int kNumWarps = kBlockSize / 32;
constexpr int kTileSize = 32768;

__device__ __forceinline__ void reduce_pair(
    float& sum,
    float& sq_sum,
    float* shared_sum,
    float* shared_sq_sum) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr unsigned mask = 0xffffffffu;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
        sq_sum += __shfl_down_sync(mask, sq_sum, offset);
    }

    if (lane == 0) {
        shared_sum[warp] = sum;
        shared_sq_sum[warp] = sq_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float s = lane < kNumWarps ? shared_sum[lane] : 0.0f;
        float q = lane < kNumWarps ? shared_sq_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_down_sync(mask, s, offset);
            q += __shfl_down_sync(mask, q, offset);
        }

        if (lane == 0) {
            shared_sum[kNumWarps] = s;
            shared_sq_sum[kNumWarps] = q;
        }
    }
    __syncthreads();

    sum = shared_sum[kNumWarps];
    sq_sum = shared_sq_sum[kNumWarps];
}

__global__ void cooperative_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    float* __restrict__ row_sum,
    float* __restrict__ row_sq_sum,
    int n,
    int rows,
    int n_tiles,
    float eps) {
    cg::grid_group grid = cg::this_grid();

    // Initialize the per-row accumulators before any tile contributes.
    for (int row = blockIdx.x * blockDim.x + threadIdx.x;
         row < rows;
         row += gridDim.x * blockDim.x) {
        row_sum[row] = 0.0f;
        row_sq_sum[row] = 0.0f;
    }
    grid.sync();

    const int64_t task_count = static_cast<int64_t>(rows) * n_tiles;

    // Compute and accumulate statistics for each row tile.
    for (int64_t task = blockIdx.x; task < task_count; task += gridDim.x) {
        const int row = static_cast<int>(task / n_tiles);
        const int tile =
            static_cast<int>(task - static_cast<int64_t>(row) * n_tiles);
        const int tile_start = tile * kTileSize;
        const int remaining = n - tile_start;
        const int tile_len = remaining < kTileSize ? remaining : kTileSize;
        const int base = row * n + tile_start;

        float sum = 0.0f;
        float sq_sum = 0.0f;
        for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
            const float v = x[base + i];
            sum += v;
            sq_sum = fmaf(v, v, sq_sum);
        }

        __shared__ float shared_sum[kNumWarps + 1];
        __shared__ float shared_sq_sum[kNumWarps + 1];
        reduce_pair(sum, sq_sum, shared_sum, shared_sq_sum);

        if (threadIdx.x == 0) {
            atomicAdd(&row_sum[row], sum);
            atomicAdd(&row_sq_sum[row], sq_sum);
        }
    }

    // All tile contributions are complete before normalization begins.
    grid.sync();

    for (int64_t task = blockIdx.x; task < task_count; task += gridDim.x) {
        const int row = static_cast<int>(task / n_tiles);
        const int tile =
            static_cast<int>(task - static_cast<int64_t>(row) * n_tiles);
        const int tile_start = tile * kTileSize;
        const int remaining = n - tile_start;
        const int tile_len = remaining < kTileSize ? remaining : kTileSize;
        const int base = row * n + tile_start;

        const float mean = row_sum[row] / static_cast<float>(n);
        float variance = row_sq_sum[row] / static_cast<float>(n) - mean * mean;
        variance = fmaxf(variance, 0.0f);
        const float inv_std = rsqrtf(variance + eps);

        for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
            const int index = base + i;
            const int param_index = tile_start + i;
            const float normalized = (x[index] - mean) * inv_std;
            output[index] = normalized * weight[param_index] + bias[param_index];
        }
    }
}

torch::Tensor layer_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
    c10::cuda::CUDAGuard device_guard(x.device());

    int n = static_cast<int>(weight.numel());
    int rows = static_cast<int>(x.numel() / n);
    int n_tiles = (n + kTileSize - 1) / kTileSize;

    auto output = torch::empty_like(x);
    auto row_sum = torch::empty({rows}, x.options());
    auto row_sq_sum = torch::empty({rows}, x.options());

    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int active_blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm,
        cooperative_layer_norm_kernel,
        kBlockSize,
        0));

    const int64_t task_count = static_cast<int64_t>(rows) * n_tiles;
    const int64_t resident_limit =
        static_cast<int64_t>(active_blocks_per_sm) * prop.multiProcessorCount;
    const int grid_blocks = static_cast<int>(
        std::max<int64_t>(1, std::min(task_count, resident_limit)));

    float eps_f = static_cast<float>(eps);
    const float* x_ptr = x.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();
    float* row_sum_ptr = row_sum.data_ptr<float>();
    float* row_sq_sum_ptr = row_sq_sum.data_ptr<float>();

    void* args[] = {
        &x_ptr,
        &weight_ptr,
        &bias_ptr,
        &output_ptr,
        &row_sum_ptr,
        &row_sq_sum_ptr,
        &n,
        &rows,
        &n_tiles,
        &eps_f
    };

    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(cooperative_layer_norm_kernel),
        dim3(grid_blocks),
        dim3(kBlockSize),
        args,
        0,
        stream.stream()));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="cooperative_layer_norm_cuda",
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
