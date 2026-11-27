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
    long long total)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long pixel =
        static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK + warp;

    if (pixel >= total) {
        return;
    }

    const long long base = pixel * channels;
    float value = FLT_MAX;

    // Peel channels until the convolution pointer is aligned for float4 loads.
    const int misalignment = static_cast<int>(base & 3LL);
    const int peel = min(channels, (4 - misalignment) & 3);

    for (int c = lane; c < peel; c += 32) {
        value = fminf(value, conv[base + c] + bias[c]);
    }

    const int vector_count = (channels - peel) / 4;
    for (int v = lane; v < vector_count; v += 32) {
        const int c = peel + v * 4;

        const float4 cv =
            *reinterpret_cast<const float4*>(conv + base + c);

        float4 bv;
        if ((c & 3) == 0) {
            bv = *reinterpret_cast<const float4*>(bias + c);
        } else {
            // The convolution pointer is aligned after peeling, but the
            // corresponding bias address may not be aligned.
            bv.x = bias[c];
            bv.y = bias[c + 1];
            bv.z = bias[c + 2];
            bv.w = bias[c + 3];
        }

        value = fminf(value, cv.x + bv.x);
        value = fminf(value, cv.y + bv.y);
        value = fminf(value, cv.z + bv.z);
        value = fminf(value, cv.w + bv.w);
    }

    const int tail_start = peel + vector_count * 4;
    for (int c = tail_start + lane; c < channels; c += 32) {
        value = fminf(value, conv[base + c] + bias[c]);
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
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must be four-dimensional");

    const c10::cuda::CUDAGuard device_guard(conv.device());

    const int batch = static_cast<int>(conv.size(0));
    const int channels = static_cast<int>(conv.size(1));
    const int height = static_cast<int>(conv.size(2));
    const int width = static_cast<int>(conv.size(3));
    const long long total =
        static_cast<long long>(batch) * height * width;

    auto out = torch::empty({batch, 1, height, width}, conv.options());

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    bias_min_tanh_nhwc_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_ext = load_inline(
    name="fused_bias_min_tanh_nhwc_vectorized_ext",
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
        self.conv = self.conv.to(memory_format=torch.channels_last)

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
