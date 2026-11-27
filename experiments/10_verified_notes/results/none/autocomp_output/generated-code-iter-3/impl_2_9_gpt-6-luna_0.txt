import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_fused_postconv_cpp = r"""
torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias);
"""

_fused_postconv_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void fused_min_tanh_kernel(
    const float* __restrict__ conv,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total_positions,
    int channels) {
    constexpr int warps_per_block = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t first_q =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    const int64_t q_stride =
        static_cast<int64_t>(gridDim.x) * warps_per_block;

    // A warp reduces the contiguous channel values for each spatial position.
    for (int64_t q = first_q; q < total_positions; q += q_stride) {
        float min_value = FLT_MAX;
        for (int c = lane; c < channels; c += 32) {
            const float value = conv[q * channels + c] + bias[c];
            min_value = value < min_value ? value : min_value;
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, min_value, offset);
            min_value = other < min_value ? other : min_value;
        }

        if (lane == 0) {
            out[q] = tanhf(tanhf(min_value));
        }
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor conv, torch::Tensor bias) {
    TORCH_CHECK(conv.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(conv.scalar_type() == torch::kFloat32, "conv must be float32");
    TORCH_CHECK(bias.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(
        conv.is_contiguous(c10::MemoryFormat::ChannelsLast),
        "conv must be channels-last contiguous");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(conv.dim() == 4, "conv must have shape [N, C, H, W]");

    const c10::cuda::CUDAGuard device_guard(conv.device());
    const int64_t batch = conv.size(0);
    const int channels = static_cast<int>(conv.size(1));
    const int64_t height = conv.size(2);
    const int64_t width = conv.size(3);
    const int64_t total_positions = batch * height * width;

    auto out = torch::empty(
        {batch, 1, height, width},
        conv.options().memory_format(c10::MemoryFormat::ChannelsLast));

    if (total_positions == 0) {
        return out;
    }

    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    constexpr int max_blocks = 8192;
    const int64_t needed_blocks =
        (total_positions + warps_per_block - 1) / warps_per_block;
    const int blocks = static_cast<int>(
        needed_blocks < max_blocks ? needed_blocks : max_blocks);

    fused_min_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        conv.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total_positions,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_fused_postconv = load_inline(
    name="fused_postconv_min_tanh_channels_last",
    cpp_sources=_fused_postconv_cpp,
    cuda_sources=_fused_postconv_cuda,
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv.weight.data = self.conv.weight.data.contiguous(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _fused_postconv.fused_min_tanh_cuda(conv, self.conv.bias)
