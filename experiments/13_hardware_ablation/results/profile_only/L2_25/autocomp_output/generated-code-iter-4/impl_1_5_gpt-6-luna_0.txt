import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_cpp_source = r"""
#include <torch/extension.h>

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_min_tanh", &fused_min_tanh, "Fused bias, channel min, and tanh");
}
"""

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_channels_last_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t spatial,
    int channels)
{
    const int64_t pixel =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n = blockIdx.y;

    if (pixel >= spatial) {
        return;
    }

    // x has logical shape [N, C, H, W] and channels-last storage.
    const int64_t base = (n * spatial + pixel) * channels;
    float v = x[base] + bias[0];

    for (int c = 1; c < channels; ++c) {
        v = fminf(v, x[base + c] + bias[c]);
    }

    v = tanhf(v);
    v = tanhf(v);
    out[n * spatial + pixel] = v;
}

torch::Tensor fused_min_tanh(torch::Tensor x, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && bias.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "Expected float32 input");
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "Expected float32 bias");
    TORCH_CHECK(
        x.is_contiguous(at::MemoryFormat::ChannelsLast),
        "Convolution output must use channels-last storage");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());

    const int64_t n = x.size(0);
    const int channels = static_cast<int>(x.size(1));
    const int64_t spatial = x.size(2) * x.size(3);

    // Default allocation gives the contiguous [N, 1, H, W] output expected.
    auto out = torch::empty({n, 1, x.size(2), x.size(3)}, x.options());

    constexpr int threads = 256;
    const dim3 blocks(
        static_cast<unsigned int>((spatial + threads - 1) / threads),
        static_cast<unsigned int>(n));

    fused_min_tanh_channels_last_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        spatial,
        channels);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cuda_ops = load_inline(
    name="fused_min_tanh_channels_last_extension",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    extra_cflags=["-O3"],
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
        conv = F.conv2d(
            x,
            self.conv.weight,
            None,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return _cuda_ops.fused_min_tanh(conv, self.conv.bias)
