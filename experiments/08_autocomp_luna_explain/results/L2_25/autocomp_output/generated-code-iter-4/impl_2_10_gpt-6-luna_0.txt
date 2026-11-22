import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_sources = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/MemoryFormat.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_nhwc_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int pixels)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int pixel = blockIdx.x * warps_per_block + warp_in_block;

    if (pixel >= pixels) {
        return;
    }

    // The convolution output is physically laid out as NHWC.
    const int base = pixel * channels;
    float local_min = CUDART_INF_F;
    int local_nan = 0;

    for (int c = lane; c < channels; c += 32) {
        const float value = x[base + c] + bias[c];
        if (isnan(value)) {
            local_nan = 1;
        } else {
            local_min = fminf(local_min, value);
        }
    }

    // Reduce each pixel's channel values within its warp.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_min = __shfl_down_sync(0xffffffff, local_min, offset);
        const int other_nan = __shfl_down_sync(0xffffffff, local_nan, offset);
        local_min = fminf(local_min, other_min);
        local_nan |= other_nan;
    }

    if (lane == 0) {
        float result = local_nan ? nanf("") : tanhf(local_min);
        if (!local_nan) {
            result = tanhf(result);
        }
        out[pixel] = result;
    }
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "inputs must be float32");
    TORCH_CHECK(x.dim() == 4, "convolution output must be 4D");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
                "convolution output must be channels-last");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1),
                "bias size must match channels");
    TORCH_CHECK(x.device() == bias.device(),
                "inputs must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int n = static_cast<int>(x.size(0));
    const int channels = static_cast<int>(x.size(1));
    const int height = static_cast<int>(x.size(2));
    const int width = static_cast<int>(x.size(3));
    const int pixels = n * height * width;

    auto out = torch::empty({n, 1, height, width}, x.options());

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int blocks = (pixels + warps_per_block - 1) / warps_per_block;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_min_tanh_nhwc_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        pixels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="fused_min_tanh_channels_last",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_min_tanh"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_ops.fused_min_tanh(conv_out, self.conv.bias)
