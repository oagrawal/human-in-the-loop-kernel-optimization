import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postprocess_cpp = r"""
#include <torch/extension.h>

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void fused_postprocess_channels_last_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t spatial,
    int channels) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    const int64_t batch = blockIdx.y;

    float minimum = INFINITY;
    if (pixel < spatial) {
        const int64_t pixel_base =
            (batch * spatial + pixel) * static_cast<int64_t>(channels);
        const float* pixel_raw = raw + pixel_base;

        const int vector_channels = channels & ~3;
        const bool aligned =
            ((reinterpret_cast<uintptr_t>(pixel_raw) |
              reinterpret_cast<uintptr_t>(bias)) & 15) == 0;

        if (aligned) {
            // Each lane processes four adjacent channels per vector load.
            for (int c = lane * 4; c < vector_channels; c += 32 * 4) {
                const float4 values =
                    *reinterpret_cast<const float4*>(pixel_raw + c);
                const float4 biases =
                    *reinterpret_cast<const float4*>(bias + c);
                minimum = fminf(minimum, values.x + biases.x);
                minimum = fminf(minimum, values.y + biases.y);
                minimum = fminf(minimum, values.z + biases.z);
                minimum = fminf(minimum, values.w + biases.w);
            }

            // Process any channels left after the vectorized prefix.
            for (int c = vector_channels + lane; c < channels; c += 32) {
                minimum = fminf(minimum, pixel_raw[c] + bias[c]);
            }
        } else {
            // Unaligned pixel bases use scalar loads for all channels.
            for (int c = lane; c < channels; c += 32) {
                minimum = fminf(minimum, pixel_raw[c] + bias[c]);
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        minimum = fminf(minimum, __shfl_down_sync(0xffffffff, minimum, offset));
    }

    if (lane == 0 && pixel < spatial) {
        out[batch * spatial + pixel] = tanhf(tanhf(minimum));
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;

    auto out = torch::empty({batch, 1, height, width}, raw.options());
    constexpr int threads = 256;
    const dim3 grid(
        static_cast<unsigned int>((spatial + 7) / 8),
        static_cast<unsigned int>(batch));

    fused_postprocess_channels_last_kernel<<<
        grid, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
        raw.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        spatial,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_channels_last_vectorized",
    cpp_sources=_fused_postprocess_cpp,
    cuda_sources=_fused_postprocess_cuda,
    functions=["fused_postprocess_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        raw = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        return _fused_postprocess.fused_postprocess_cuda(raw, self.conv.bias)
