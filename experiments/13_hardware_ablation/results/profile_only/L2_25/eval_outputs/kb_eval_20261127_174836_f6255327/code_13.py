import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_post_ops_cpp = r"""
torch::Tensor reduce_tanh_cuda(torch::Tensor x, torch::Tensor bias);
"""

_post_ops_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void reduce_tanh_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t total,
    int64_t hw,
    int channels) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t n = idx / hw;
    const int64_t spatial = idx - n * hw;
    const int64_t base = n * static_cast<int64_t>(channels) * hw + spatial;

    float minimum = __half2float(x[base]) + bias[0];
    for (int c = 1; c < channels; ++c) {
        const float value =
            __half2float(x[base + static_cast<int64_t>(c) * hw]) + bias[c];
        if (isnan(value) || value < minimum) {
            minimum = value;
        }
    }

    out[idx] = tanhf(tanhf(minimum));
}

torch::Tensor reduce_tanh_cuda(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kHalf, "input must be float16");
    TORCH_CHECK(x.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(x.dim() == 4, "input must be a 4D NCHW tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "bias must be float32");
    TORCH_CHECK(bias.is_contiguous(), "bias must be contiguous");
    TORCH_CHECK(bias.numel() == x.size(1), "bias size must match channels");
    TORCH_CHECK(bias.device() == x.device(),
                "bias and input must be on the same device");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t h = x.size(2);
    const int64_t w = x.size(3);
    const int64_t hw = h * w;
    const int64_t total = n * hw;

    auto out = torch::empty({n, 1, h, w}, bias.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);

    reduce_tanh_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        total,
        hw,
        channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_post_ops = load_inline(
    name="fused_channel_min_bias_two_tanh_fp16",
    cpp_sources=_post_ops_cpp,
    cuda_sources=_post_ops_cuda,
    functions=["reduce_tanh_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        conv = self.conv
        x_half = x.to(dtype=torch.float16)
        weight_half = conv.weight.to(dtype=torch.float16)

        y = F.conv2d(
            x_half,
            weight_half,
            bias=None,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
        )
        return _post_ops.reduce_tanh_cuda(y, conv.bias)


def get_inputs():
    return [torch.rand(128, 16, 256, 256)]


def get_init_inputs():
    return [16, 64, 3]
