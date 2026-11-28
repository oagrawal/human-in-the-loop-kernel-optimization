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

template <int CHANNELS>
__global__ void channel_min_and_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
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
        batch_idx * static_cast<int64_t>(channels) * spatial_size + spatial_idx;

    float minimum = input[base];

    if constexpr (CHANNELS == 0) {
        for (int c = 1; c < channels; ++c) {
            const float value =
                input[base + static_cast<int64_t>(c) * spatial_size];
            if (isnan(value)) {
                minimum = value;
            } else if (!isnan(minimum) && value < minimum) {
                minimum = value;
            }
        }
    } else {
        #pragma unroll
        for (int c = 1; c < CHANNELS; ++c) {
            const float value =
                input[base + static_cast<int64_t>(c) * spatial_size];
            if (isnan(value)) {
                minimum = value;
            } else if (!isnan(minimum) && value < minimum) {
                minimum = value;
            }
        }
    }

    output[idx] = __tanhf(__tanhf(minimum));
}

template <int CHANNELS>
void launch_channel_kernel(
    const float* input,
    float* output,
    int channels,
    int64_t spatial_size,
    int64_t total_positions,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    channel_min_and_tanh_kernel<CHANNELS><<<blocks, threads, 0, stream>>>(
        input, output, channels, spatial_size, total_positions);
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
    if (total_positions == 0) {
        return output;
    }

    const auto stream = at::cuda::getCurrentCUDAStream();

    switch (channels) {
        case 1:
            launch_channel_kernel<1>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 2:
            launch_channel_kernel<2>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 3:
            launch_channel_kernel<3>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 4:
            launch_channel_kernel<4>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 8:
            launch_channel_kernel<8>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 16:
            launch_channel_kernel<16>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 32:
            launch_channel_kernel<32>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        case 64:
            launch_channel_kernel<64>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
        default:
            launch_channel_kernel<0>(
                input.data_ptr<float>(), output.data_ptr<float>(), channels,
                spatial_size, total_positions, stream);
            break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

_extension = load_inline(
    name="conv_channel_min_tanh_specialized",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["conv_and_postprocess"],
    extra_cflags=["-O3", "-std=c++17"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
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
