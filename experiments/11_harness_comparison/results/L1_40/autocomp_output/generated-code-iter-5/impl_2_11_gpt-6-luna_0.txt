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
#include <mutex>
#include <unordered_set>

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
    const int tid = threadIdx.x;
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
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

    __shared__ float warp_sums[kWarpsPerBlock];
    __shared__ float warp_sq_sums[kWarpsPerBlock];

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
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int p = tid; p < n_tiles; p += blockDim.x) {
        const int stats_index = row * n_tiles + p;
        sum += partial_sum[stats_index];
        sq_sum += partial_sq_sum[stats_index];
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

    // Configure the device's persisting-L2 capacity once per device.
    cudaDeviceProp prop;
    const int device = x.get_device();
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    static std::mutex config_mutex;
    static std::unordered_set<int> configured_devices;
    {
        std::lock_guard<std::mutex> lock(config_mutex);
        if (configured_devices.find(device) == configured_devices.end()) {
            C10_CUDA_CHECK(cudaDeviceSetLimit(
                cudaLimitPersistingL2CacheSize,
                prop.persistingL2CacheMaxSize));
            configured_devices.insert(device);
        }
    }

    // Apply a persisting access-policy window to the reusable affine weight.
    const size_t weight_bytes =
        static_cast<size_t>(n) * sizeof(float);
    size_t window_bytes = weight_bytes;
    if (prop.accessPolicyMaxWindowSize > 0 &&
        window_bytes > prop.accessPolicyMaxWindowSize) {
        window_bytes = prop.accessPolicyMaxWindowSize;
    }

    float hit_ratio = 1.0f;
    const size_t persisting_capacity = prop.persistingL2CacheMaxSize;
    if (window_bytes > persisting_capacity && window_bytes > 0) {
        hit_ratio = static_cast<float>(persisting_capacity) /
                    static_cast<float>(window_bytes);
    }

    cudaStreamAttrValue stream_attr{};
    stream_attr.accessPolicyWindow.base_ptr =
        const_cast<float*>(weight.data_ptr<float>());
    stream_attr.accessPolicyWindow.num_bytes = window_bytes;
    stream_attr.accessPolicyWindow.hitRatio = hit_ratio;
    stream_attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    stream_attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    C10_CUDA_CHECK(cudaStreamSetAttribute(
        stream,
        cudaStreamAttributeAccessPolicyWindow,
        &stream_attr));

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
    name="large_row_layer_norm_l2_persisting_cuda",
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
