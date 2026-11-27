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
        const int64_t pixel_index = batch * spatial + pixel;
        const int64_t pixel_base = pixel_index * static_cast<int64_t>(channels);
        const int vector_channels = channels & ~3;

        // float4 accesses require a 16-byte-aligned pixel base. When it is
        // aligned, process the channel prefix with vector loads.
        if ((pixel_base & 3LL) == 0) {
            const int vector_count = vector_channels / 4;
            const float4* raw_vectors =
                reinterpret_cast<const float4*>(raw + pixel_base);
            const float4* bias_vectors =
                reinterpret_cast<const float4*>(bias);

            for (int v = lane; v < vector_count; v += 32) {
                const float4 rv = raw_vectors[v];
                const float4 bv = bias_vectors[v];
                minimum = fminf(minimum, rv.x + bv.x);
                minimum = fminf(minimum, rv.y + bv.y);
                minimum = fminf(minimum, rv.z + bv.z);
                minimum = fminf(minimum, rv.w + bv.w);
            }

            for (int c = vector_channels + lane; c < channels; c += 32) {
                minimum = fminf(
                    minimum, raw[pixel_base + c] + bias[c]);
            }
        } else {
            // The pixel base may be unaligned when the channel count is not
            // divisible by four, so use scalar loads for this pixel.
            for (int c = lane; c < channels; c += 32) {
                minimum = fminf(
                    minimum, raw[pixel_base + c] + bias[c]);
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        minimum = fminf(
            minimum, __shfl_down_sync(0xffffffff, minimum, offset));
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
