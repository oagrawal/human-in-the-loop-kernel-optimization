import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>

__global__ void bias_min_tanh_pixel_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total)
{
    const long long pixel =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pixel >= total) {
        return;
    }

    const long long base = pixel * channels;
    float value = FLT_MAX;
    for (int c = 0; c < channels; ++c) {
        value = fminf(value, conv[base + c] + bias[c]);
    }
    out[pixel] = tanhf(tanhf(value));
}

// One warp reduces the contiguous channels of one NHWC pixel. When the pixel
// base is suitably aligned, each lane processes a contiguous float4 group.
__global__ void bias_min_tanh_warp_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * 8 + warp;
    if (pixel >= total) {
        return;
    }

    const long long base = pixel * channels;
    float value = FLT_MAX;

    if ((base & 3LL) == 0) {
        const int vector_groups = channels / 4;
        const float4* conv4 =
            reinterpret_cast<const float4*>(conv + base);
        const float4* bias4 =
            reinterpret_cast<const float4*>(bias);

        for (int group = lane; group < vector_groups; group += 32) {
            const float4 cv = conv4[group];
            const float4 bv = bias4[group];

            float local_min = fminf(cv.x + bv.x, cv.y + bv.y);
            local_min = fminf(local_min, cv.z + bv.z);
            local_min = fminf(local_min, cv.w + bv.w);
            value = fminf(value, local_min);
        }

        // Process any channels not covered by complete float4 groups.
        const int vector_channels = vector_groups * 4;
        for (int c = vector_channels + lane; c < channels; c += 32) {
            value = fminf(value, conv[base + c] + bias[c]);
        }
    } else {
        // A pixel may be misaligned when the channel count is not a multiple
        // of four. Use scalar loads for that pixel to preserve alignment.
        for (int c = lane; c < channels; c += 32) {
            value = fminf(value, conv[base + c] + bias[c]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fminf(value, __shfl_down_sync(0xffffffff, value, offset));
    }

    if (lane == 0) {
        out[pixel] = tanhf(tanhf(value));
    }
}

torch::Tensor fused_post_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total = static_cast<long long>(batch) * height * width;

    auto out = torch::empty(
        {batch, 1, height, width},
        conv.options().memory_format(c10::MemoryFormat::ChannelsLast));

    if (channels <= 8) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        bias_min_tanh_pixel_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            total);
    } else {
        constexpr int threads = 256;  // 8 warps, one pixel per warp
        const int blocks = static_cast<int>((total + 7) / 8);
        bias_min_tanh_warp_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            conv.data_ptr<float>(),
            bias.data_ptr<float>(),
            out.data_ptr<float>(),
            channels,
            total);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="channels_last_fused_bias_min_tanh_vectorized_ext",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_post_cuda"],
    with_cuda=True,
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        torch.backends.cudnn.benchmark = True
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        y = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _ext.fused_post_cuda(y, self.conv.bias)
