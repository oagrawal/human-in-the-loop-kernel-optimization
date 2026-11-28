import torch
import torch.nn as nn
import torch.nn.functional as F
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

void relu_inplace(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");

    const int64_t n = x.numel();
    if (n == 0) return;

    c10::cuda::CUDAGuard device_guard(x.device());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    relu_kernel<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void add_relu_inplace(torch::Tensor x, torch::Tensor skip) {
    TORCH_CHECK(x.is_cuda() && skip.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.device() == skip.device(), "inputs must be on the same device");
    TORCH_CHECK(x.is_contiguous() && skip.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                skip.scalar_type() == at::kFloat, "inputs must be float32");
    TORCH_CHECK(x.sizes() == skip.sizes(), "input shapes must match");

    const int64_t n = x.numel();
    if (n == 0) return;

    c10::cuda::CUDAGuard device_guard(x.device());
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
            name="resblock_bn_folded_pointwise_v1",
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
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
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

        for name in ("conv1", "conv2", "downsample"):
            self.register_buffer(f"_folded_{name}_weight", None, persistent=False)
            self.register_buffer(f"_folded_{name}_bias", None, persistent=False)

    def _clear_folded_cache(self):
        for name in ("conv1", "conv2", "downsample"):
            setattr(self, f"_folded_{name}_weight", None)
            setattr(self, f"_folded_{name}_bias", None)

    def train(self, mode=True):
        self._clear_folded_cache()
        return super().train(mode)

    def _folded_parameters(self, name, conv, bn):
        # Keep the folded expression connected to the parameters when gradients
        # are enabled; cache the result for ordinary inference.
        if torch.is_grad_enabled():
            scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            weight = conv.weight * scale.reshape(-1, 1, 1, 1)
            bias = bn.bias - bn.running_mean * scale
            return weight, bias

        weight_name = f"_folded_{name}_weight"
        bias_name = f"_folded_{name}_bias"
        weight = getattr(self, weight_name)
        bias = getattr(self, bias_name)

        if weight is None:
            scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
            weight = conv.weight * scale.reshape(-1, 1, 1, 1)
            bias = bn.bias - bn.running_mean * scale
            setattr(self, weight_name, weight)
            setattr(self, bias_name, bias)

        return weight, bias

    def _conv_bn(self, x, name, conv, bn):
        weight, bias = self._folded_parameters(name, conv, bn)
        return F.conv2d(
            x,
            weight,
            bias,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
        )

    def forward(self, x):
        down_conv, down_bn = self.downsample[0], self.downsample[1]
        identity = self._conv_bn(x, "downsample", down_conv, down_bn)

        out = self._conv_bn(x, "conv1", self.conv1, self.bn1)
        out = _CudaReluInplace.apply(out)

        out = self._conv_bn(out, "conv2", self.conv2, self.bn2)
        return _CudaAddReluInplace.apply(out, identity)
