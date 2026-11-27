import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_sources = r"""
torch::Tensor fused_min_tanh(torch::Tensor x);
"""

_cuda_sources = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

template <int CHANNELS>
__global__ void min_tanh_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t channels,
    int64_t spatial,
    int64_t batch)
{
    const int64_t n = blockIdx.y;
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= batch || p >= spatial) return;

    const int64_t base = n * channels * spatial + p;
    float m = x[base];
    const int64_t channel_count = CHANNELS == 0 ? channels : CHANNELS;

    #pragma unroll 4
    for (int64_t c = 1; c < channel_count; ++c) {
        const float v = x[base + c * spatial];
        if (isnan(v)) {
            m = v;
        } else if (!isnan(m) && v < m) {
            m = v;
        }
    }

    out[n * spatial + p] = tanhf(tanhf(m));
}

torch::Tensor fused_min_tanh(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be CUDA");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 4, "input must be NCHW");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t batch = x.size(0);
    const int64_t channels = x.size(1);
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t spatial = h * w;

    auto out = torch::empty({batch, 1, h, w}, x.options());

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial + threads - 1) / threads),
        static_cast<unsigned int>(batch));

    if (channels == 64) {
        min_tanh_kernel<64><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), channels, spatial, batch);
    } else {
        min_tanh_kernel<0><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), channels, spatial, batch);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_fused_ops = load_inline(
    name="fused_min_tanh_inline_cuda",
    cpp_sources=_cpp_sources,
    cuda_sources=_cuda_sources,
    functions=["fused_min_tanh"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return _fused_ops.fused_min_tanh(self.conv(x))
