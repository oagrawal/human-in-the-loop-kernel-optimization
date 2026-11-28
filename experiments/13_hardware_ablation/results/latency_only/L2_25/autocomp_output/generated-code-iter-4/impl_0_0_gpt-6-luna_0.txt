import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/ops/conv2d.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input);

struct PersistingCacheInfo {
    size_t capacity;
    size_t max_window;
};

static PersistingCacheInfo get_persisting_cache_info(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, PersistingCacheInfo> cache;

    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }

    int max_persisting_bytes = 0;
    int max_window_bytes = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_persisting_bytes, cudaDevAttrMaxPersistingL2CacheSize, device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_window_bytes, cudaDevAttrAccessPolicyMaxWindowSize, device));

    size_t capacity = max_persisting_bytes > 0
        ? static_cast<size_t>(max_persisting_bytes)
        : 0;
    if (capacity > 0) {
        C10_CUDA_CHECK(cudaDeviceSetLimit(
            cudaLimitPersistingL2CacheSize, capacity));
        size_t actual_capacity = 0;
        C10_CUDA_CHECK(cudaDeviceGetLimit(
            &actual_capacity, cudaLimitPersistingL2CacheSize));
        capacity = actual_capacity;
    }

    PersistingCacheInfo info{
        capacity,
        max_window_bytes > 0 ? static_cast<size_t>(max_window_bytes) : 0
    };
    cache.emplace(device, info);
    return info;
}

torch::Tensor conv_and_postprocess(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    c10::cuda::CUDAGuard device_guard(input.device());

    const auto cache_info = get_persisting_cache_info(input.get_device());
    const size_t weight_bytes =
        static_cast<size_t>(weight.numel()) * weight.element_size();
    const size_t window_bytes = cache_info.max_window == 0
        ? 0
        : std::min(weight_bytes, cache_info.max_window);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool policy_applied = false;

    if (cache_info.capacity > 0 && window_bytes > 0) {
        cudaStreamAttrValue attribute{};
        attribute.accessPolicyWindow.base_ptr = weight.data_ptr();
        attribute.accessPolicyWindow.num_bytes = window_bytes;
        attribute.accessPolicyWindow.hitRatio = std::min(
            1.0f,
            static_cast<float>(cache_info.capacity) /
                static_cast<float>(window_bytes));
        attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

        C10_CUDA_CHECK(cudaStreamSetAttribute(
            stream, cudaStreamAttributeAccessPolicyWindow, &attribute));
        policy_applied = true;
    }

    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};

    auto conv_output = at::conv2d(
        input,
        weight,
        std::optional<torch::Tensor>(bias),
        stride,
        padding,
        dilation,
        1);

    // Remove the policy before enqueuing the postprocessing kernel.
    if (policy_applied) {
        cudaStreamAttrValue reset{};
        reset.accessPolicyWindow.num_bytes = 0;
        reset.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        reset.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        C10_CUDA_CHECK(cudaStreamSetAttribute(
            stream, cudaStreamAttributeAccessPolicyWindow, &reset));
    }

    return channel_min_and_tanh_cuda(conv_output);
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void channel_min_and_tanh_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t spatial_size,
    int64_t total_positions) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base =
        batch_idx * channels * spatial_size + spatial_idx;

    float minimum = input[base];
    #pragma unroll 4
    for (int c = 1; c < channels; ++c) {
        const float value =
            input[base + static_cast<int64_t>(c) * spatial_size];
        if (isnan(value)) {
            minimum = value;
        } else if (!isnan(minimum) && value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t spatial_size = height * width;
    const int64_t total_positions = batch * spatial_size;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    channel_min_and_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        spatial_size,
        total_positions);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_extension = load_inline(
    name="conv_and_channel_min_tanh_persisting_l2",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_and_postprocess"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _extension.conv_and_postprocess(
            x, self.conv.weight, self.conv.bias
        )
