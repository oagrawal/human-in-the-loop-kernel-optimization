import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_post_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_post_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_min_tanh_kernel(
    const __half* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int height,
    int width,
    int64_t total_positions
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_positions) return;

    const int64_t spatial_size = static_cast<int64_t>(height) * width;
    const int64_t batch_idx = idx / spatial_size;
    const int64_t spatial_idx = idx - batch_idx * spatial_size;
    const int64_t base = batch_idx * channels * spatial_size + spatial_idx;

    float min_val = __half2float(conv[base]) + bias[0];
    bool has_nan = isnan(min_val);

    for (int c = 1; c < channels; ++c) {
        const float value =
            __half2float(conv[base + static_cast<int64_t>(c) * spatial_size]) + bias[c];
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
    const int64_t total_positions = static_cast<int64_t>(batch) * height * width;

    auto out = torch::empty(
        {batch, 1, height, width},
        conv.options().dtype(torch::kFloat32)
    );

    if (total_positions == 0) return out;

    c10::cuda::CUDAGuard device_guard(conv.device());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_positions + threads - 1) / threads);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(conv.data_ptr<at::Half>()),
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
    name="fused_conv_min_two_tanh_fp16",
    cpp_sources=_fused_post_cpp,
    cuda_sources=_fused_post_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """FP16 convolution followed by a channel-wise minimum and two tanh operations."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = F.conv2d(
            x.to(dtype=torch.float16),
            self.conv.weight.to(dtype=torch.float16),
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_post.fused_min_tanh_cuda(conv, self.conv.bias)
