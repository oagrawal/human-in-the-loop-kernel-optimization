import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_post_nhwc(torch::Tensor conv_out, torch::Tensor bias);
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

__global__ void fused_post_nhwc_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int64_t total_pixels,
    int channels)
{
    constexpr unsigned int mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t pixel = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_block;

    float local_min = INFINITY;
    bool local_nan = false;

    if (pixel < total_pixels) {
        const int64_t pixel_offset = pixel * channels;

        // float4 loads require both the pixel data and bias addresses to be
        // 16-byte aligned. If this pixel is unaligned, scan it scalarly.
        if (((pixel_offset & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(conv_out + pixel_offset) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(bias) & 15) == 0)) {
            const float4* pixel_vectors =
                reinterpret_cast<const float4*>(conv_out + pixel_offset);
            const float4* bias_vectors =
                reinterpret_cast<const float4*>(bias);
            const int vector_count = channels / 4;

            // Each lane processes four adjacent channels per vector load.
            for (int vi = lane; vi < vector_count; vi += 32) {
                const float4 x = pixel_vectors[vi];
                const float4 b = bias_vectors[vi];

                const float v0 = x.x + b.x;
                const float v1 = x.y + b.y;
                const float v2 = x.z + b.z;
                const float v3 = x.w + b.w;

                if (isnan(v0)) local_nan = true;
                else local_min = fminf(local_min, v0);
                if (isnan(v1)) local_nan = true;
                else local_min = fminf(local_min, v1);
                if (isnan(v2)) local_nan = true;
                else local_min = fminf(local_min, v2);
                if (isnan(v3)) local_nan = true;
                else local_min = fminf(local_min, v3);
            }

            // Process any channels left after the complete float4 vectors.
            for (int c = vector_count * 4 + lane; c < channels; c += 32) {
                const float v = conv_out[pixel_offset + c] + bias[c];
                if (isnan(v)) local_nan = true;
                else local_min = fminf(local_min, v);
            }
        } else {
            // An unaligned pixel cannot use aligned float4 loads.
            for (int c = lane; c < channels; c += 32) {
                const float v = conv_out[pixel_offset + c] + bias[c];
                if (isnan(v)) local_nan = true;
                else local_min = fminf(local_min, v);
            }
        }
    }

    const unsigned int nan_votes = __ballot_sync(mask, local_nan);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, local_min, offset);
        local_min = fminf(local_min, other);
    }

    if (lane == 0 && pixel < total_pixels) {
        const float min_val = nan_votes ? NAN : local_min;
        output[pixel] = tanhf(tanhf(min_val));
    }
}

torch::Tensor fused_post_nhwc(torch::Tensor conv_out, torch::Tensor bias) {
    TORCH_CHECK(conv_out.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv_out.scalar_type() == at::kFloat, "conv_out must be float32");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(conv_out.dim() == 4, "conv_out must be 4D");
    TORCH_CHECK(conv_out.is_contiguous(at::MemoryFormat::ChannelsLast),
                "conv_out must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(conv_out.device());

    const int64_t n = conv_out.size(0);
    const int channels = static_cast<int>(conv_out.size(1));
    const int64_t height = conv_out.size(2);
    const int64_t width = conv_out.size(3);
    const int64_t total_pixels = n * height * width;

    auto output = torch::empty({n, 1, height, width}, conv_out.options());

    if (total_pixels > 0) {
        constexpr int threads = 128;
        const int blocks = static_cast<int>((total_pixels + 3) / 4);
        fused_post_nhwc_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv_out.data_ptr<float>(),
            bias.data_ptr<float>(),
            output.data_ptr<float>(),
            total_pixels,
            channels);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return output;
}
"""

_fused_post_module = load_inline(
    name="fused_conv_min_tanh_nhwc_tiled_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_post_nhwc"],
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
        return _fused_post_module.fused_post_nhwc(conv_out, self.conv.bias)
