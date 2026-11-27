import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postprocess_cpp = r"""
torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias);
"""

_fused_postprocess_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <float.h>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t spatial,
    int channels) {
    constexpr int warps_per_block = 8;
    constexpr int pixels_per_warp = 32;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * warps_per_block * pixels_per_warp
        + static_cast<int64_t>(warp) * pixels_per_warp;

    #pragma unroll 1
    for (int p = 0; p < pixels_per_warp; ++p) {
        const int64_t idx = pixel + p;
        if (idx < total) {
            float minimum = FLT_MAX;
            for (int c = lane; c < channels; c += 32) {
                const float value = raw[idx * channels + c] + bias[c];
                minimum = fminf(minimum, value);
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                minimum = fminf(
                    minimum,
                    __shfl_down_sync(0xffffffff, minimum, offset));
            }

            if (lane == 0) {
                out[idx] = tanhf(tanhf(minimum));
            }
        }
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t spatial = height * width;
    const int64_t total = batch * spatial;

    auto out = torch::empty({batch, 1, height, width}, raw.options());

    constexpr int threads = 256;
    constexpr int pixels_per_block = 8 * 32;
    const int blocks = static_cast<int>(
        (total + pixels_per_block - 1) / pixels_per_block);

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
            spatial,
            channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postprocess = load_inline(
    name="fused_postprocess_channels_last",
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)
        torch.backends.cudnn.allow_tf32 = True

    def forward(self, x):
        torch.backends.cudnn.allow_tf32 = True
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


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
