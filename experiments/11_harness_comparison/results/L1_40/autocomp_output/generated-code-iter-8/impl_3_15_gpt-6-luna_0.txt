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

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;
constexpr int kNumWarps = kBlockSize / 32;

__device__ __forceinline__ void reduce_block_pair(
    float& sum,
    float& sq_sum,
    float* shared_sum,
    float* shared_sq_sum) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned mask = 0xffffffffu;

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
        float warp_sum = lane < kNumWarps ? shared_sum[lane] : 0.0f;
        float warp_sq_sum = lane < kNumWarps ? shared_sq_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            warp_sum += __shfl_down_sync(mask, warp_sum, offset);
            warp_sq_sum += __shfl_down_sync(mask, warp_sq_sum, offset);
        }

        if (lane == 0) {
            shared_sum[kNumWarps] = warp_sum;
            shared_sq_sum[kNumWarps] = warp_sq_sum;
        }
    }
    __syncthreads();

    sum = shared_sum[kNumWarps];
    sq_sum = shared_sq_sum[kNumWarps];
}

__device__ __forceinline__ void compute_partial_stats(
    const float* __restrict__ x,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    int task,
    int n,
    int n_tiles,
    float* shared_sum,
    float* shared_sq_sum) {
    const int row = task / n_tiles;
    const int tile = task - row * n_tiles;
    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int tid = threadIdx.x;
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
    for (int v = tid; v < vector_count; v += blockDim.x) {
        const int i = prefix + 4 * v;
        const float4 values = *reinterpret_cast<const float4*>(x + base + i);

        sum += values.x + values.y + values.z + values.w;
        sq_sum = fmaf(values.x, values.x, sq_sum);
        sq_sum = fmaf(values.y, values.y, sq_sum);
        sq_sum = fmaf(values.z, values.z, sq_sum);
        sq_sum = fmaf(values.w, values.w, sq_sum);
    }

    const int tail_start = prefix + vector_count * 4;
    for (int i = tail_start + tid; i < tile_len; i += blockDim.x) {
        const float value = x[base + i];
        sum += value;
        sq_sum = fmaf(value, value, sq_sum);
    }

    reduce_block_pair(sum, sq_sum, shared_sum, shared_sq_sum);

    if (tid == 0) {
        const int stats_index = row * n_tiles + tile;
        partial_sum[stats_index] = sum;
        partial_sq_sum[stats_index] = sq_sum;
    }
}

__device__ __forceinline__ void normalize_tile(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_sq_sum,
    float* __restrict__ output,
    int task,
    int n,
    int n_tiles,
    float eps,
    float* shared_sum,
    float* shared_sq_sum) {
    const int row = task / n_tiles;
    const int tile = task - row * n_tiles;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int p = tid; p < n_tiles; p += blockDim.x) {
        const int stats_index = row * n_tiles + p;
        sum += partial_sum[stats_index];
        sq_sum += partial_sq_sum[stats_index];
    }

    reduce_block_pair(sum, sq_sum, shared_sum, shared_sq_sum);

    const float mean = sum / static_cast<float>(n);
    float variance = sq_sum / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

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
    for (int v = tid; v < vector_count; v += blockDim.x) {
        const int i = prefix + 4 * v;
        const float4 xv = *reinterpret_cast<const float4*>(x + base + i);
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

    const int tail_start = prefix + vector_count * 4;
    for (int i = tail_start + tid; i < tile_len; i += blockDim.x) {
        const float normalized = (x[base + i] - mean) * inv_std;
        const int param_index = tile_start + i;
        output[base + i] =
            normalized * weight[param_index] + bias[param_index];
    }
}

__global__ void fused_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_sq_sum,
    float* __restrict__ output,
    int* __restrict__ barrier,
    int n,
    int rows,
    int n_tiles,
    float eps) {
    __shared__ float shared_sum[kNumWarps + 1];
    __shared__ float shared_sq_sum[kNumWarps + 1];

    const int total_tasks = rows * n_tiles;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        compute_partial_stats(
            x, partial_sum, partial_sq_sum, task, n, n_tiles,
            shared_sum, shared_sq_sum);
    }

    // The host limits the cooperative grid to the number of simultaneously
    // resident blocks, so every block can safely participate in this barrier.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(barrier, 1);
        while (atomicAdd(barrier, 0) < gridDim.x) {
        }
        __threadfence();
    }
    __syncthreads();

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        normalize_tile(
            x, weight, bias, partial_sum, partial_sq_sum, output,
            task, n, n_tiles, eps, shared_sum, shared_sq_sum);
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
    int total_tasks = rows * n_tiles;

    auto output = torch::empty_like(x);
    auto partial_sum = torch::empty({rows, n_tiles}, x.options());
    auto partial_sq_sum = torch::empty({rows, n_tiles}, x.options());
    auto barrier = torch::empty({1}, x.options().dtype(torch::kInt32));

    const auto stream_obj = at::cuda::getCurrentCUDAStream(x.get_device());
    const cudaStream_t stream = stream_obj.stream();
    C10_CUDA_CHECK(cudaMemsetAsync(
        barrier.data_ptr<int>(), 0, sizeof(int), stream));

    cudaDeviceProp prop;
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, x.get_device()));

    int active_blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm, fused_layer_norm_kernel, kBlockSize, 0));

    int grid_size = active_blocks_per_sm * prop.multiProcessorCount;
    if (grid_size > total_tasks) {
        grid_size = total_tasks;
    }

    auto* x_ptr = x.data_ptr<float>();
    auto* weight_ptr = weight.data_ptr<float>();
    auto* bias_ptr = bias.data_ptr<float>();
    auto* partial_sum_ptr = partial_sum.data_ptr<float>();
    auto* partial_sq_sum_ptr = partial_sq_sum.data_ptr<float>();
    auto* output_ptr = output.data_ptr<float>();
    auto* barrier_ptr = barrier.data_ptr<int>();
    float eps_f = static_cast<float>(eps);

    void* args[] = {
        &x_ptr, &weight_ptr, &bias_ptr,
        &partial_sum_ptr, &partial_sq_sum_ptr, &output_ptr,
        &barrier_ptr, &n, &rows, &n_tiles, &eps_f
    };

    size_t window_bytes = weight.numel() * sizeof(float);
    if (window_bytes > prop.accessPolicyMaxWindowSize) {
        window_bytes = prop.accessPolicyMaxWindowSize;
    }
    size_t persisting_limit = window_bytes;
    if (persisting_limit > prop.persistingL2CacheMaxSize) {
        persisting_limit = prop.persistingL2CacheMaxSize;
    }
    C10_CUDA_CHECK(
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persisting_limit));

    cudaStreamAttrValue policy = {};
    policy.accessPolicyWindow.base_ptr = weight_ptr;
    policy.accessPolicyWindow.num_bytes = window_bytes;
    policy.accessPolicyWindow.hitRatio = 1.0f;
    policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    C10_CUDA_CHECK(cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &policy));

    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(fused_layer_norm_kernel),
        dim3(grid_size, 1, 1),
        dim3(kBlockSize, 1, 1),
        args,
        0,
        stream));

    cudaStreamAttrValue reset_policy = {};
    reset_policy.accessPolicyWindow.num_bytes = 0;
    C10_CUDA_CHECK(cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &reset_policy));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="persistent_cooperative_layer_norm",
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
