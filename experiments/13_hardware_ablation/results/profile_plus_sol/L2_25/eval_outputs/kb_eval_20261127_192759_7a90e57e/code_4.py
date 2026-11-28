import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias);
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_post_nhwc_tiled_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total,
    int channels,
    int warps_per_pixel)
{
    constexpr int kPixelsPerBlock = 4;

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pixel_in_block = warp_in_block / warps_per_pixel;
    const int warp_for_pixel = warp_in_block % warps_per_pixel;
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * kPixelsPerBlock + pixel_in_block;
    const bool pixel_valid = pixel < total;

    float local_min = INFINITY;
    int has_nan = 0;

    // Each warp handles one contiguous 32-channel tile. For channel counts
    // larger than the tiles covered by the pixel's warps, iterate by tiles.
    const int channel_stride = warps_per_pixel * 32;
    for (int c = warp_for_pixel * 32 + lane; c < channels; c += channel_stride) {
        if (pixel_valid) {
            const float v = conv_out[pixel * channels + c] + bias[c];
            if (isnan(v)) {
                has_nan = 1;
            } else if (v < local_min) {
                local_min = v;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(0xffffffff, local_min, offset);
        const int other_nan = __shfl_down_sync(0xffffffff, has_nan, offset);
        if (other_min < local_min) {
            local_min = other_min;
        }
        has_nan |= other_nan;
    }

    __shared__ float warp_mins[kPixelsPerBlock * 4];
    __shared__ int warp_nans[kPixelsPerBlock * 4];

    if (lane == 0) {
        const int shared_index = pixel_in_block * warps_per_pixel + warp_for_pixel;
        warp_mins[shared_index] = local_min;
        warp_nans[shared_index] = has_nan;
    }

    // Combine the per-warp results for each pixel.
    __syncthreads();

    if (lane == 0 && warp_for_pixel == 0 && pixel_valid) {
        float min_val = INFINITY;
        int pixel_has_nan = 0;
        const int shared_base = pixel_in_block * warps_per_pixel;
        for (int w = 0; w < warps_per_pixel; ++w) {
            const float v = warp_mins[shared_base + w];
            if (v < min_val) {
                min_val = v;
            }
            pixel_has_nan |= warp_nans[shared_base + w];
        }

        if (pixel_has_nan) {
            min_val = nanf("");
        }
        output[pixel] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_post(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv_out must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const int64_t n = conv_out.size(0);
    const int channels = static_cast<int>(conv_out.size(1));
    const int64_t height = conv_out.size(2);
    const int64_t width = conv_out.size(3);
    TORCH_CHECK(bias.numel() == channels, "bias size must match channels");

    const int64_t total = n * height * width;
    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    int warps_per_pixel = (channels + 31) / 32;
    if (warps_per_pixel > 4) {
        warps_per_pixel = 4;
    }
    if (warps_per_pixel < 1) {
        warps_per_pixel = 1;
    }

    constexpr int pixels_per_block = 4;
    const int threads = pixels_per_block * warps_per_pixel * 32;
    const int blocks = static_cast<int>((total + pixels_per_block - 1) / pixels_per_block);

    fused_post_nhwc_tiled_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        total,
        channels,
        warps_per_pixel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_nhwc_tiled_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post"],
    with_cuda=True,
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

        conv_out = F.conv2d(
            x,
            self.conv.weight,
            bias=None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        conv_out = conv_out.contiguous(memory_format=torch.channels_last)
        return _fused_post_module.fused_post(conv_out, self.conv.bias)
