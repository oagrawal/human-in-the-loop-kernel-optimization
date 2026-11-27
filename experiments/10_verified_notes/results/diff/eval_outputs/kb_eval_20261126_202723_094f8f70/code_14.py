import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);

torch::Tensor conv2d_tf32(torch::Tensor input, torch::Tensor weight) {
    auto& context = at::globalContext();
    const bool previous_tf32 = context.allowTF32CuDNN();

    context.setAllowTF32CuDNN(true);
    try {
        auto result = at::convolution(
            input,
            weight,
            c10::nullopt,
            {1, 1},
            {0, 0},
            {1, 1},
            false,
            {0, 0},
            1
        );
        context.setAllowTF32CuDNN(previous_tf32);
        return result.contiguous(at::MemoryFormat::ChannelsLast);
    } catch (...) {
        context.setAllowTF32CuDNN(previous_tf32);
        throw;
    }
}
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int64_t total_positions
) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) return;

    // The convolution tensor is stored in channels-last (NHWC) memory format.
    const int64_t spatial_size = static_cast<int64_t>(height) * width;
    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t pixel_offset = (batch_idx * spatial_size + spatial_idx) * channels;

    float min_val = conv[pixel_offset] + bias[0];
    bool has_nan = isnan(min_val);

    for (int c = 1; c < channels; ++c) {
        const float value = conv[pixel_offset + c] + bias[c];
        if (isnan(value)) {
            has_nan = true;
        } else {
            min_val = fminf(min_val, value);
        }
    }

    if (has_nan) min_val = nanf("");
    out[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const int64_t total_positions =
        static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    c10::cuda::CUDAGuard device_guard(conv.device());
    constexpr int threads = 256;
    const int blocks =
        static_cast<int>((total_positions + threads - 1) / threads);

    fused_min_tanh_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()
    >>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        height,
        width,
        total_positions
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_post = load_inline(
    name="fused_conv_min_two_tanh_channels_last",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["conv2d_tf32", "fused_min_tanh_cuda"],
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
        conv = _fused_post.conv2d_tf32(x, self.conv.weight)
        return _fused_post.fused_min_tanh_cuda(conv, self.conv.bias)
