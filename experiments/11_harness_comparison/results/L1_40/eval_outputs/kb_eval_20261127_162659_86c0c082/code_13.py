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

#include <algorithm>
#include <mutex>
#include <unordered_map>

constexpr int kTileSize = 32768;
constexpr int kBlockSize = 256;

struct L2DeviceInfo {
    size_t persisting_max = 0;
    size_t window_max = 0;
    size_t reserved = 0;
    bool initialized = false;
};

// Cache device limits and the configured reservation. The normalized shape is
// fixed for a given model, so the reservation normally only needs to be set once.
static L2DeviceInfo get_l2_device_info(int device, size_t weight_bytes) {
    static std::mutex mutex;
    static std::unordered_map<int, L2DeviceInfo> info_by_device;

    std::lock_guard<std::mutex> lock(mutex);
    L2DeviceInfo& info = info_by_device[device];

    if (!info.initialized) {
        cudaDeviceProp prop;
        C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        info.persisting_max = static_cast<size_t>(prop.persistingL2CacheMaxSize);
        info.window_max = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
        info.initialized = true;
    }

    const size_t target_reservation =
        std::min(weight_bytes, info.persisting_max);
    if (target_reservation > info.reserved) {
        C10_CUDA_CHECK(cudaDeviceSetLimit(
            cudaLimitPersistingL2CacheSize, target_reservation));
        info.reserved = target_reservation;
    }

    return info;
}

__device__ __forceinline__ int float4_prologue(const float* ptr, int len) {
    const int misalignment =
        static_cast<int>((reinterpret_cast<uintptr_t>(ptr) & 15ULL) / sizeof(float));
    const int needed = (4 - misalignment) & 3;
    return needed < len ? needed : len;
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
    const float* tile_ptr = x + base;

    const int prologue = float4_prologue(tile_ptr, tile_len);
    const int vector_count = (tile_len - prologue) / 4;
    const int tail_start = prologue + vector_count * 4;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    if (threadIdx.x == 0) {
        for (int i = 0; i < prologue; ++i) {
            const float value = tile_ptr[i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
        for (int i = tail_start; i < tile_len; ++i) {
            const float value = tile_ptr[i];
            sum += value;
            sq_sum = fmaf(value, value, sq_sum);
        }
    }

    for (int v = threadIdx.x; v < vector_count; v += blockDim.x) {
        const float4 values =
            reinterpret_cast<const float4*>(tile_ptr + prologue)[v];
        sum += values.x + values.y + values.z + values.w;
        sq_sum = fmaf(values.x, values.x, sq_sum);
        sq_sum = fmaf(values.y, values.y, sq_sum);
        sq_sum = fmaf(values.z, values.z, sq_sum);
        sq_sum = fmaf(values.w, values.w, sq_sum);
    }

    __shared__ float shared_sum[kBlockSize];
    __shared__ float shared_sq_sum[kBlockSize];
    const int tid = threadIdx.x;
    shared_sum[tid] = sum;
    shared_sq_sum[tid] = sq_sum;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sq_sum[tid] += shared_sq_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int stats_index = row * n_tiles + tile;
        partial_sum[stats_index] = shared_sum[0];
        partial_sq_sum[stats_index] = shared_sq_sum[0];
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

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int p = tid; p < n_tiles; p += blockDim.x) {
        const int stats_index = row * n_tiles + p;
        sum += partial_sum[stats_index];
        sq_sum += partial_sq_sum[stats_index];
    }

    __shared__ float shared_sum[kBlockSize];
    __shared__ float shared_sq_sum[kBlockSize];
    shared_sum[tid] = sum;
    shared_sq_sum[tid] = sq_sum;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
            shared_sq_sum[tid] += shared_sq_sum[tid + stride];
        }
        __syncthreads();
    }

    const float mean = shared_sum[0] / static_cast<float>(n);
    float variance = shared_sq_sum[0] / static_cast<float>(n) - mean * mean;
    variance = fmaxf(variance, 0.0f);
    const float inv_std = rsqrtf(variance + eps);

    const int tile_start = tile * kTileSize;
    const int remaining = n - tile_start;
    const int tile_len = remaining < kTileSize ? remaining : kTileSize;
    const int base = row * n + tile_start;
    const float* tile_x = x + base;
    float* tile_out = output + base;

    const int prologue = float4_prologue(tile_x, tile_len);
    const int vector_count = (tile_len - prologue) / 4;
    const int tail_start = prologue + vector_count * 4;

    if (tid == 0) {
        for (int i = 0; i < prologue; ++i) {
            const int param_index = tile_start + i;
            const float normalized = (tile_x[i] - mean) * inv_std;
            tile_out[i] = normalized * weight[param_index] + bias[param_index];
        }
        for (int i = tail_start; i < tile_len; ++i) {
            const int param_index = tile_start + i;
            const float normalized = (tile_x[i] - mean) * inv_std;
            tile_out[i] = normalized * weight[param_index] + bias[param_index];
        }
    }

    const float* vector_x_start = tile_x + prologue;
    float* vector_out_start = tile_out + prologue;
    const int param_start = tile_start + prologue;
    const bool vector_output_aligned =
        (reinterpret_cast<uintptr_t>(vector_out_start) & 15ULL) == 0;
    const bool vector_params_aligned =
        (reinterpret_cast<uintptr_t>(weight + param_start) & 15ULL) == 0 &&
        (reinterpret_cast<uintptr_t>(bias + param_start) & 15ULL) == 0;

    for (int v = tid; v < vector_count; v += blockDim.x) {
        const float4 values = reinterpret_cast<const float4*>(vector_x_start)[v];
        float4 result;

        if (vector_params_aligned) {
            const float4 w = reinterpret_cast<const float4*>(weight + param_start)[v];
            const float4 b = reinterpret_cast<const float4*>(bias + param_start)[v];
            result.x = (values.x - mean) * inv_std * w.x + b.x;
            result.y = (values.y - mean) * inv_std * w.y + b.y;
            result.z = (values.z - mean) * inv_std * w.z + b.z;
            result.w = (values.w - mean) * inv_std * w.w + b.w;
        } else {
            const int i = v * 4;
            result.x = (values.x - mean) * inv_std *
                           weight[param_start + i] +
                       bias[param_start + i];
            result.y = (values.y - mean) * inv_std *
                           weight[param_start + i + 1] +
                       bias[param_start + i + 1];
            result.z = (values.z - mean) * inv_std *
                           weight[param_start + i + 2] +
                       bias[param_start + i + 2];
            result.w = (values.w - mean) * inv_std *
                           weight[param_start + i + 3] +
                       bias[param_start + i + 3];
        }

        if (vector_output_aligned) {
            reinterpret_cast<float4*>(vector_out_start)[v] = result;
        } else {
            const int out_i = v * 4;
            tile_out[prologue + out_i] = result.x;
            tile_out[prologue + out_i + 1] = result.y;
            tile_out[prologue + out_i + 2] = result.z;
            tile_out[prologue + out_i + 3] = result.w;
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

    // Configure a persisting-L2 access-policy window for the repeatedly read
    // LayerNorm weight. The window size respects both device limits.
    const size_t weight_bytes = weight.numel() * sizeof(float);
    int device = -1;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    const L2DeviceInfo l2_info = get_l2_device_info(device, weight_bytes);

    const size_t window_bytes = std::min(
        weight_bytes,
        std::min(l2_info.persisting_max, l2_info.window_max));

    cudaStreamAttrValue window_attr{};
    if (window_bytes > 0) {
        window_attr.accessPolicyWindow.base_ptr = weight.data_ptr<float>();
        window_attr.accessPolicyWindow.num_bytes = window_bytes;
        window_attr.accessPolicyWindow.hitRatio =
            std::min(1.0, static_cast<double>(window_bytes) /
                              static_cast<double>(weight_bytes));
        window_attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        window_attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        C10_CUDA_CHECK(cudaStreamSetAttribute(
            stream, cudaStreamAttributeAccessPolicyWindow, &window_attr));
    }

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

    // Reset the stream window so subsequent work on this stream is unaffected.
    cudaStreamAttrValue reset_attr{};
    reset_attr.accessPolicyWindow.base_ptr = nullptr;
    reset_attr.accessPolicyWindow.num_bytes = 0;
    reset_attr.accessPolicyWindow.hitRatio = 0.0;
    reset_attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    reset_attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    C10_CUDA_CHECK(cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &reset_attr));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_layer_norm_module = load_inline(
    name="large_row_layer_norm_persisting_weight_cuda",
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
