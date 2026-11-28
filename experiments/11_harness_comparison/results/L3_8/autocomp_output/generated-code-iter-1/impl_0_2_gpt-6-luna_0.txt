import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_residual_add_relu_cpp = r"""
#include <torch/extension.h>

torch::Tensor residual_add_relu(torch::Tensor out, torch::Tensor identity);
"""

_residual_add_relu_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void residual_add_relu_kernel(
    float* out,
    const float* identity,
    int64_t size) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size) {
        float value = out[idx] + identity[idx];
        out[idx] = value > 0.0f ? value : 0.0f;
    }
}

torch::Tensor residual_add_relu(torch::Tensor out, torch::Tensor identity) {
    TORCH_CHECK(out.is_cuda() && identity.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(out.scalar_type() == at::kFloat && identity.scalar_type() == at::kFloat,
                "inputs must be float32");
    TORCH_CHECK(out.sizes() == identity.sizes(), "input shapes must match");
    TORCH_CHECK(out.is_contiguous() && identity.is_contiguous(),
                "inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(out.device());
    const int64_t size = out.numel();
    if (size == 0) {
        return out;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((size + threads - 1) / threads);
    residual_add_relu_kernel<<<
        blocks, threads, 0, at::cuda::getCurrentCUDAStream(out.get_device())>>>(
        out.data_ptr<float>(), identity.data_ptr<float>(), size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
"""

_residual_add_relu_ext = load_inline(
    name="residual_add_relu_ext",
    cpp_sources=_residual_add_relu_cpp,
    cuda_sources=_residual_add_relu_cuda,
    functions=["residual_add_relu"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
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

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = _residual_add_relu_ext.residual_add_relu(out, identity)
        return out


def get_inputs():
    return [torch.rand(10, 3, 224, 224)]


def get_init_inputs():
    return [3, 64, 1]
