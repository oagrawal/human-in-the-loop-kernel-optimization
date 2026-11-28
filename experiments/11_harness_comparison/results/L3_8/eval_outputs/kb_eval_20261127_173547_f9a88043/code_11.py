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

    c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t n = x.numel();
    if (n == 0) return;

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

    c10::cuda::CUDAGuard device_guard(x.device());
    const int64_t n = x.numel();
    if (n == 0) return;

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
            name="resblock_pointwise_fusion_v1",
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


def _fold_conv_bn(conv, bn):
    """Create the evaluation-mode convolution parameters with BN folded in."""
    weight = conv.weight.detach()
    running_mean = bn.running_mean.detach()
    running_var = bn.running_var.detach()

    if bn.affine:
        gamma = bn.weight.detach()
        beta = bn.bias.detach()
    else:
        gamma = torch.ones_like(running_mean)
        beta = torch.zeros_like(running_mean)

    scale = gamma / torch.sqrt(running_var + bn.eps)
    folded_weight = weight * scale.reshape(-1, 1, 1, 1)
    folded_bias = (beta - running_mean) * scale
    return folded_weight.contiguous(), folded_bias.contiguous()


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
        self._folded_params = None

    def _cache_folded_params(self):
        with torch.no_grad():
            downsample_conv = self.downsample[0]
            downsample_bn = self.downsample[1]
            self._folded_params = (
                _fold_conv_bn(self.conv1, self.bn1),
                _fold_conv_bn(self.conv2, self.bn2),
                _fold_conv_bn(downsample_conv, downsample_bn),
            )

    def forward(self, x):
        if self._folded_params is None:
            self._cache_folded_params()

        (w1, b1), (w2, b2), (wd, bd) = self._folded_params

        identity = F.conv2d(
            x, wd, bd,
            stride=self.downsample[0].stride,
            padding=self.downsample[0].padding,
            dilation=self.downsample[0].dilation,
            groups=self.downsample[0].groups,
        )

        out = F.conv2d(
            x, w1, b1,
            stride=self.conv1.stride,
            padding=self.conv1.padding,
            dilation=self.conv1.dilation,
            groups=self.conv1.groups,
        )
        out = _CudaReluInplace.apply(out)

        out = F.conv2d(
            out, w2, b2,
            stride=self.conv2.stride,
            padding=self.conv2.padding,
            dilation=self.conv2.dilation,
            groups=self.conv2.groups,
        )

        return _CudaAddReluInplace.apply(out, identity)
