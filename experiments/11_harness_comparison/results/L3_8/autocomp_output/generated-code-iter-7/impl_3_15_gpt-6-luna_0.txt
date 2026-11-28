import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_residual_relu_cpp = r"""
torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b);
"""

_residual_relu_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <C10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void residual_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = a[idx] + b[idx];
        out[idx] = (sum < 0.0f) ? 0.0f : sum;
    }
}

torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");

    const bool both_channels_last =
        a.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        b.is_contiguous(at::MemoryFormat::ChannelsLast);
    const bool both_contiguous = a.is_contiguous() && b.is_contiguous();
    TORCH_CHECK(both_channels_last || both_contiguous,
                "inputs must have matching contiguous layouts");

    // Flattened indexing is valid for either matching physical layout.
    // empty_like preserves the input's memory format.
    auto out = torch::empty_like(a);
    const int64_t size = a.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);

    if (size > 0) {
        residual_relu_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            size);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_residual_relu_ext = load_inline(
    name="residual_relu_channels_last_ext",
    cpp_sources=_residual_relu_cpp,
    cuda_sources=_residual_relu_cuda,
    functions=["residual_relu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels * self.expansion,
                kernel_size=1,
                stride=stride,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride

        # Store convolution parameters in channels-last format as well.
        self.to(memory_format=torch.channels_last)

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        identity = self.downsample(x)
        return _residual_relu_ext.residual_relu_cuda(out, identity)
