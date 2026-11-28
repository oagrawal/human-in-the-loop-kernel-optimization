import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_add_relu", &fused_add_relu_cuda, "Fused residual add and ReLU");
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void fused_add_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        // Preserve NaNs, as a ReLU comparison does.
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

torch::Tensor fused_add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");

    const bool a_channels_last = a.is_contiguous(at::MemoryFormat::ChannelsLast);
    const bool b_channels_last = b.is_contiguous(at::MemoryFormat::ChannelsLast);
    TORCH_CHECK(a_channels_last == b_channels_last,
                "inputs must use the same memory format");
    TORCH_CHECK(a.is_contiguous() || a_channels_last,
                "input a must be contiguous or channels-last contiguous");
    TORCH_CHECK(b.is_contiguous() || b_channels_last,
                "input b must be contiguous or channels-last contiguous");

    c10::cuda::CUDAGuard device_guard(a.device());
    auto output_options = a.options().memory_format(
        a_channels_last ? at::MemoryFormat::ChannelsLast
                        : at::MemoryFormat::Contiguous);
    auto out = torch::empty(a.sizes(), output_options);

    const int64_t n = a.numel();
    if (n > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        fused_add_relu_kernel<<<
            blocks, threads, 0, at::cuda::getCurrentCUDAStream(a.get_device())
        >>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_fused_ext = None


def _get_fused_ext():
    global _fused_ext
    if _fused_ext is None:
        _fused_ext = load_inline(
            name="residual_add_relu_channels_last",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _fused_ext


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels * self.expansion,
                kernel_size=1, stride=stride, bias=False
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

        # Store convolution weights in channels-last format.
        self.to(memory_format=torch.channels_last)

    def forward(self, x):
        # Convert once at the block boundary; keep subsequent feature maps
        # channels-last through the convolutions and normalization layers.
        x = x.contiguous(memory_format=torch.channels_last)

        identity = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        return _get_fused_ext().fused_add_relu(out, identity)
