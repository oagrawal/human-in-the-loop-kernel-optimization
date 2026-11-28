import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>
#include <ATen/ops/conv2d.h>
#include <optional>
#include <vector>

torch::Tensor channel_min_and_tanh_cuda(torch::Tensor input);

torch::Tensor conv_and_postprocess(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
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

__device__ __forceinline__ float nan_min_scalar(float minimum, float value) {
    if (isnan(value)) {
        return value;
    }
    if (!isnan(minimum) && value < minimum) {
        return value;
    }
    return minimum;
}

__device__ __forceinline__ float4 update_min4(float4 minimum, float4 value) {
    minimum.x = nan_min_scalar(minimum.x, value.x);
    minimum.y = nan_min_scalar(minimum.y, value.y);
    minimum.z = nan_min_scalar(minimum.z, value.z);
    minimum.w = nan_min_scalar(minimum.w, value.w);
    return minimum;
}

__device__ __forceinline__ float4 load4_or_scalar(const float* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15) == 0) {
        return *reinterpret_cast<const float4*>(ptr);
    }
    return make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

__global__ void channel_min_and_tanh_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t spatial_size,
    int64_t tiles_per_batch,
    int64_t total_tiles) {
    const int64_t tile =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tile >= total_tiles) {
        return;
    }

    const int64_t batch_idx = tile / tiles_per_batch;
    const int64_t spatial_idx = (tile - batch_idx * tiles_per_batch) * 4;
    const int64_t batch_base = batch_idx * channels * spatial_size;
    const int64_t output_base = batch_idx * spatial_size + spatial_idx;
    const int64_t remaining = spatial_size - spatial_idx;

    if (remaining >= 4) {
        float4 minimum = load4_or_scalar(input + batch_base + spatial_idx);

        #pragma unroll 4
        for (int c = 1; c < channels; ++c) {
            const float* ptr =
                input + batch_base + static_cast<int64_t>(c) * spatial_size
                + spatial_idx;
            minimum = update_min4(minimum, load4_or_scalar(ptr));
        }

        float4 result = make_float4(
            tanhf(tanhf(minimum.x)),
            tanhf(tanhf(minimum.y)),
            tanhf(tanhf(minimum.z)),
            tanhf(tanhf(minimum.w)));

        float* out_ptr = output + output_base;
        if ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) {
            *reinterpret_cast<float4*>(out_ptr) = result;
        } else {
            out_ptr[0] = result.x;
            out_ptr[1] = result.y;
            out_ptr[2] = result.z;
            out_ptr[3] = result.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < remaining) {
                float minimum = input[batch_base + spatial_idx + i];
                #pragma unroll 4
                for (int c = 1; c < channels; ++c) {
                    const float value = input[
                        batch_base + static_cast<int64_t>(c) * spatial_size
                        + spatial_idx + i];
                    minimum = nan_min_scalar(minimum, value);
                }
                output[output_base + i] = tanhf(tanhf(minimum));
            }
        }
    }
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
    const int64_t tiles_per_batch = (spatial_size + 3) / 4;
    const int64_t total_tiles = batch * tiles_per_batch;

    auto output = torch::empty({batch, 1, height, width}, input.options());

    if (total_tiles > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total_tiles + threads - 1) / threads);

        channel_min_and_tanh_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            channels,
            spatial_size,
            tiles_per_batch,
            total_tiles);

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
"""

_extension = load_inline(
    name="conv_and_channel_min_tanh_vectorized",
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
