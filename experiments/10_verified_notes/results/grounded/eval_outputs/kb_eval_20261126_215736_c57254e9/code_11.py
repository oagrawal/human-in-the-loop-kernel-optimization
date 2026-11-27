import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_ext = load_inline(
    name="fused_min_tanh_channels_last_ext",
    cpp_sources=r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh_cuda(torch::Tensor x);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh", &fused_min_tanh_cuda);
}
""",
    cuda_sources=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int channels,
    int64_t plane,
    int64_t total) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t spatial_idx =
        static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + warp_in_block;

    if (spatial_idx >= total) return;

    const int64_t batch = spatial_idx / plane;
    const int64_t spatial = spatial_idx % plane;
    const int64_t pixel_base = (batch * plane + spatial) * channels;

    float v = INFINITY;
    for (int c = lane; c < channels; c += 32) {
        v = fminf(v, x[pixel_base + c]);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffff, v, offset));
    }

    if (lane == 0) {
        out[spatial_idx] = tanhf(tanhf(v));
    }
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
    TORCH_CHECK(x.dim() == 4, "x must have shape [N, C, H, W]");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "x must be channels-last contiguous");

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t plane = x.size(2) * x.size(3);
    const int64_t total = n * plane;

    auto out = torch::empty({n, 1, x.size(2), x.size(3)}, x.options());
    if (total == 0) return out;

    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads / 32 - 1) / (threads / 32));

    fused_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), channels, plane, total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
""",
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv = self.conv.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return _ext.fused_min_tanh(x=self.conv(x))
