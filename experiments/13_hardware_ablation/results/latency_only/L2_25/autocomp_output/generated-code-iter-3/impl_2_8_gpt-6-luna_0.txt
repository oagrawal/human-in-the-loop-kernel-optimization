import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_postprocess_cpp = r"""
torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input);
"""

_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

__global__ void channel_min_small_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t total_positions) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) {
        return;
    }

    const int64_t base = idx * static_cast<int64_t>(channels);
    float minimum = input[base];

    for (int c = 1; c < channels; ++c) {
        const float value = input[base + c];
        if (isnan(value)) {
            minimum = value;
        } else if (!isnan(minimum) && value < minimum) {
            minimum = value;
        }
    }

    output[idx] = tanhf(tanhf(minimum));
}

// One warp processes one spatial position, giving coalesced channel loads.
__global__ void channel_min_warp_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t total_positions) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;

    if (idx >= total_positions) {
        return;
    }

    const int64_t base = idx * static_cast<int64_t>(channels);
    float local_min = CUDART_INF_F;
    int local_index = INT_MAX;
    int local_nan = 0;

    for (int c = lane; c < channels; c += 32) {
        const float value = input[base + c];
        if (isnan(value)) {
            local_nan = 1;
        } else if (value < local_min || (value == local_min && c < local_index)) {
            local_min = value;
            local_index = c;
        }
    }

    constexpr unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(mask, local_min, offset);
        const int other_index = __shfl_down_sync(mask, local_index, offset);
        const int other_nan = __shfl_down_sync(mask, local_nan, offset);

        if (other_index < local_index ||
            (other_index == local_index && other_min < local_min)) {
            local_min = other_min;
            local_index = other_index;
        }
        local_nan |= other_nan;
    }

    if (lane == 0) {
        const float minimum = local_nan ? nanf("") : local_min;
        output[idx] = tanhf(tanhf(minimum));
    }
}

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [N, C, H, W]");
    TORCH_CHECK(
        input.is_contiguous(at::MemoryFormat::ChannelsLast),
        "input must be channels-last contiguous");

    c10::cuda::CUDAGuard device_guard(input.device());

    const int64_t batch = input.size(0);
    const int channels = static_cast<int>(input.size(1));
    const int64_t height = input.size(2);
    const int64_t width = input.size(3);
    const int64_t total_positions = batch * height * width;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    if (total_positions == 0) {
        return output;
    }

    if (channels < 8) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>(
            (total_positions + threads - 1) / threads);
        channel_min_small_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_positions);
    } else {
        constexpr int threads = 256;
        constexpr int warps_per_block = threads / 32;
        const int blocks = static_cast<int>(
            (total_positions + warps_per_block - 1) / warps_per_block);
        channel_min_warp_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            total_positions);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_postprocess = load_inline(
    name="fused_channel_min_tanh_channels_last_warp",
    cpp_sources=_postprocess_cpp,
    cuda_sources=_postprocess_cuda,
    functions=["channel_min_and_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        x = self.conv(x).contiguous(memory_format=torch.channels_last)
        return _postprocess.channel_min_and_tanh_cuda(x)
