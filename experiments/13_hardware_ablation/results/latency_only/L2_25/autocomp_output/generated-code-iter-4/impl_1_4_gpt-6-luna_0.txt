import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_fused_post = load_inline(
    name="fused_conv_min_tanh_channels_last",
    cpp_sources=r"""
#include <torch/extension.h>

void launch_fused_min_tanh(
    torch::Tensor input,
    torch::Tensor output,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w);

torch::Tensor fused_post(torch::Tensor input) {
    const auto n = input.size(0);
    const auto h = input.size(2);
    const auto w = input.size(3);

    auto output = torch::empty({n, 1, h, w}, input.options());
    launch_fused_min_tanh(
        input,
        output,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3));
    return output;
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t channels,
    int64_t height,
    int64_t plane_size,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
    const int64_t batch = static_cast<int64_t>(blockIdx.y);
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (pixel >= plane_size) {
        return;
    }

    const int64_t width = plane_size / height;
    const int64_t h = pixel / width;
    const int64_t w = pixel - h * width;
    const int64_t base = batch * stride_n + h * stride_h + w * stride_w;

    float minimum = input[base];
    bool nan_seen = isnan(minimum);

    for (int64_t c = 1; c < channels; ++c) {
        const float value = input[base + c * stride_c];
        if (isnan(value)) {
            minimum = value;
            nan_seen = true;
        } else if (!nan_seen && value < minimum) {
            minimum = value;
        }
    }

    output[batch * plane_size + pixel] = tanhf(tanhf(minimum));
}

void launch_fused_min_tanh(
    torch::Tensor input,
    torch::Tensor output,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
    const int64_t n = input.size(0);
    const int64_t channels = input.size(1);
    const int64_t height = input.size(2);
    const int64_t plane_size = height * input.size(3);

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((plane_size + threads - 1) / threads),
        static_cast<unsigned int>(n));

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        channels,
        height,
        plane_size,
        stride_n,
        stride_c,
        stride_h,
        stride_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
    functions=["fused_post"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _fused_post.fused_post(self.conv(x))
