import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_post_ops_cpp = r"""
torch::Tensor reduce_tanh_cuda(torch::Tensor x);
"""

_post_ops_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void reduce_tanh_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t total,
    int64_t hw,
    int channels) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int64_t n = idx / hw;
    int64_t spatial = idx - n * hw;
    int64_t base = n * channels * hw + spatial;

    float minimum = x[base];
    for (int c = 1; c < channels; ++c) {
        float value = x[base + static_cast<int64_t>(c) * hw];
        if (isnan(value) || value < minimum) {
            minimum = value;
        }
    }

    float result = tanhf(minimum);
    result = tanhf(result);
    out[idx] = result;
}

torch::Tensor reduce_tanh_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 4, "input must be a 4D NCHW tensor");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t hw = h * w;
    const int64_t total = n * hw;

    auto out = torch::empty({n, 1, h, w}, x.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    reduce_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        hw,
        channels);

    return out;
}
"""

_post_ops = load_inline(
    name="fused_channel_min_two_tanh",
    cpp_sources=_post_ops_cpp,
    cuda_sources=_post_ops_cuda,
    functions=["reduce_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    """
    Performs a convolution, channel-wise minimum, and two successive tanh operations.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        return _post_ops.reduce_tanh_cuda(x)


batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3


def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]


def get_init_inputs():
    return [in_channels, out_channels, kernel_size]
