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
#include <cfloat>
#include <algorithm>

__global__ void fused_postprocess_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int channels) {
    constexpr int warps_per_block = 8;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;
    const int64_t warp_stride =
        static_cast<int64_t>(gridDim.x) * warps_per_block;

    // The convolution output is logically NCHW but physically NHWC.
    // Each warp processes one pixel, with its lanes spanning channels.
    for (int64_t pixel = warp_id; pixel < total; pixel += warp_stride) {
        float minimum = FLT_MAX;
        const int64_t base = pixel * channels;

        for (int c = lane; c < channels; c += 32) {
            minimum = fminf(minimum, raw[base + c] + bias[c]);
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other =
                __shfl_down_sync(0xffffffff, minimum, offset);
            minimum = fminf(minimum, other);
        }

        if (lane == 0) {
            out[pixel] = tanhf(tanhf(minimum));
        }
    }
}

torch::Tensor fused_postprocess_cuda(torch::Tensor raw, torch::Tensor bias) {
    const int64_t batch = raw.size(0);
    const int channels = static_cast<int>(raw.size(1));
    const int64_t height = raw.size(2);
    const int64_t width = raw.size(3);
    const int64_t total = batch * height * width;

    auto out = torch::empty({batch, 1, height, width}, raw.options());

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int64_t needed_blocks =
        (total + warps_per_block - 1) / warps_per_block;
    const int blocks = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>(needed_blocks, 4096)));

    fused_postprocess_kernel<<<
        blocks, threads, 0,
        at::cuda::getCurrentCUDAStream(raw.get_device()).stream()>>>(
            raw.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            total,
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).to(
            memory_format=torch.channels_last
        )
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
