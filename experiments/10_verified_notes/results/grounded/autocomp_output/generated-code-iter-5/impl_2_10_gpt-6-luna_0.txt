import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_ext = load_inline(
    name="fused_min_tanh_channels_last_ext",
    cpp_sources=r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias);
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int channels,
    int64_t plane,
    int64_t total) {
    constexpr int warps_per_block = 4;

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t spatial_idx =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

    // Each warp handles one spatial position, with lanes reducing channels.
    if (spatial_idx >= total) {
        return;
    }

    const int64_t batch = spatial_idx / plane;
    const int64_t spatial = spatial_idx % plane;
    const int64_t base = (batch * plane + spatial) * channels;

    float v = INFINITY;
    for (int c = lane; c < channels; c += 32) {
        v = fminf(v, x[base + c] + bias[c]);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }

    if (lane == 0) {
        out[spatial_idx] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "x must be channels-last contiguous");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1), "bias size must match channels");

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t plane = h * w;
    const int64_t total = n * plane;

    // Keep the result in the original [N, 1, H, W] contiguous layout.
    auto out = torch::empty({n, 1, h, w}, x.options());

    constexpr int warps_per_block = 4;
    constexpr int threads = warps_per_block * 32;
    const int blocks = static_cast<int>(
        (total + warps_per_block - 1) / warps_per_block);

    fused_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        channels,
        plane,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
""",
    functions=["fused_min_tanh_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).to(
            memory_format=torch.channels_last
        )

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        conv_out = self.conv._conv_forward(x, self.conv.weight, None)
        return _ext.fused_min_tanh_cuda(conv_out, self.conv.bias)
