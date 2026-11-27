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

__global__ void bias_min_tanh_nhwc_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    long long total_pixels)
{
    const int lane = threadIdx.x & 31;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * (blockDim.x / 32) +
        (threadIdx.x >> 5);

    if (pixel >= total_pixels) {
        return;
    }

    float value = FLT_MAX;
    const long long base = pixel * channels;
    const int vector_channels = channels & ~3;

    // A float4 load requires both channel bases to be 16-byte aligned.
    // For pixels whose channel base is misaligned, use scalar loads.
    if ((base & 3LL) == 0) {
        for (int c = lane * 4; c < vector_channels; c += 128) {
            const float4 conv4 =
                *reinterpret_cast<const float4*>(conv + base + c);
            const float4 bias4 =
                *reinterpret_cast<const float4*>(bias + c);

            value = fminf(value, conv4.x + bias4.x);
            value = fminf(value, conv4.y + bias4.y);
            value = fminf(value, conv4.z + bias4.z);
            value = fminf(value, conv4.w + bias4.w);
        }

        // Process any channels not covered by complete float4 loads.
        for (int c = vector_channels + lane; c < channels; c += 32) {
            value = fminf(value, conv[base + c] + bias[c]);
        }
    } else {
        for (int c = lane; c < channels; c += 32) {
            value = fminf(value, conv[base + c] + bias[c]);
        }
    }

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
    TORCH_CHECK(
        conv.is_contiguous(at::MemoryFormat::ChannelsLast),
        "conv must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total_pixels =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 128;
    constexpr long long warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total_pixels + warps_per_block - 1) / warps_per_block);

    bias_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total_pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_channels_last_ext",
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
        x = x.contiguous(memory_format=torch.channels_last)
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
