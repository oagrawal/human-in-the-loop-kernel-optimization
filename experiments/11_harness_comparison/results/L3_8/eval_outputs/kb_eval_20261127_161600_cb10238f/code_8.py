import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

void relu_inplace(torch::Tensor x);
void add_relu_inplace(torch::Tensor x, torch::Tensor skip);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void relu_kernel(float* x, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = (v < 0.0f) ? 0.0f : v;
    }
}

__global__ void add_relu_kernel(float* x, const float* skip, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] + skip[i];
        x[i] = (v < 0.0f) ? 0.0f : v;
    }
}

static bool supported_contiguous_layout(const torch::Tensor& x) {
    return x.is_contiguous() ||
           x.is_contiguous(at::MemoryFormat::ChannelsLast);
}

void relu_inplace(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(supported_contiguous_layout(x),
                "x must be contiguous or channels-last contiguous");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");

    c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t n = x.numel();
    if (n == 0) {
        return;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    relu_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void add_relu_inplace(torch::Tensor x, torch::Tensor skip) {
    TORCH_CHECK(x.is_cuda() && skip.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == skip.device(), "inputs must be on the same device");
    TORCH_CHECK(supported_contiguous_layout(x) &&
                supported_contiguous_layout(skip),
                "inputs must be contiguous or channels-last contiguous");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                skip.scalar_type() == at::kFloat, "inputs must be float32");
    TORCH_CHECK(x.sizes() == skip.sizes(), "input shapes must match");
    TORCH_CHECK(x.strides() == skip.strides(), "input strides must match");

    c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t n = x.numel();
    if (n == 0) {
        return;
    }

    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    add_relu_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), skip.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_POINTWISE_EXT = None


def _get_pointwise_ext():
    global _POINTWISE_EXT
    if _POINTWISE_EXT is None:
        _POINTWISE_EXT = load_inline(
            name="resblock_pointwise_channels_last_v1",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["relu_inplace", "add_relu_inplace"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _POINTWISE_EXT


class _CudaReluInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        _get_pointwise_ext().relu_inplace(x)
        ctx.mark_dirty(x)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        return grad_output * (y > 0).to(grad_output.dtype)


class _CudaAddReluInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, skip):
        _get_pointwise_ext().add_relu_inplace(x, skip)
        ctx.mark_dirty(x)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        grad = grad_output * (y > 0).to(grad_output.dtype)
        return grad, grad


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

        # Store convolution weights in channels-last format as well.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                module.to(memory_format=torch.channels_last)

    def forward(self, x):
        # Convert the input once; the convolution and batch-normalization
        # paths then retain channels-last activations.
        x = x.contiguous(memory_format=torch.channels_last)

        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = _CudaReluInplace.apply(out)

        out = self.conv2(out)
        out = self.bn2(out)

        return _CudaAddReluInplace.apply(out, identity)
