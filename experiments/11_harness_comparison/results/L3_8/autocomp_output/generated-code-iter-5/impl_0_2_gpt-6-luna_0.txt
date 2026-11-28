import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor add_relu_cuda(torch::Tensor a, torch::Tensor b);

torch::Tensor add_relu(torch::Tensor a, torch::Tensor b) {
    return add_relu_cuda(a, b);
}
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/MemoryFormat.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void add_relu_kernel(
    const float* a,
    const float* b,
    float* out,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float value = a[i] + b[i];
        out[i] = (value < 0.0f) ? 0.0f : value;
    }
}

torch::Tensor add_relu_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "add_relu expects CUDA tensors");
    TORCH_CHECK(a.sizes() == b.sizes(), "input shapes must match");
    TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");
    TORCH_CHECK(
        a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
        "add_relu expects float32 tensors"
    );

    const bool a_contiguous =
        a.is_contiguous() || a.is_contiguous(at::MemoryFormat::ChannelsLast);
    const bool b_contiguous =
        b.is_contiguous() || b.is_contiguous(at::MemoryFormat::ChannelsLast);
    TORCH_CHECK(a_contiguous && b_contiguous,
                "inputs must be contiguous in standard or channels-last format");

    // Flat elementwise indexing requires both tensors to have the same layout.
    for (int64_t dim = 0; dim < a.dim(); ++dim) {
        TORCH_CHECK(a.stride(dim) == b.stride(dim),
                    "inputs must have matching strides");
    }

    auto out = at::empty_like(a, a.options(), at::MemoryFormat::Preserve);
    const int64_t n = a.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);

    if (blocks > 0) {
        auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
        add_relu_kernel<<<blocks, threads, 0, stream>>>(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out;
}
"""

_ADD_RELU_EXT = None


def _get_add_relu_extension():
    global _ADD_RELU_EXT
    if _ADD_RELU_EXT is None:
        _ADD_RELU_EXT = load_inline(
            name="model_new_add_relu_channels_last_cuda",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["add_relu"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ADD_RELU_EXT


class _AddRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, add_relu_op):
        out = add_relu_op(a, b)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (out,) = ctx.saved_tensors
        grad = grad_out * (out > 0).to(dtype=grad_out.dtype)
        return grad, grad, None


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

        # Store 4-D parameters in channels-last format for the convolution paths.
        self.to(memory_format=torch.channels_last)
        self._add_relu_op = _get_add_relu_extension().add_relu

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        identity = self.downsample(x)
        return _AddRelu.apply(out, identity, self._add_relu_op)
