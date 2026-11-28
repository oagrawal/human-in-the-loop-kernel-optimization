import torch
import torch.nn as nn
import torch.nn.functional as F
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

    if (!a.is_contiguous()) a = a.contiguous();
    if (!b.is_contiguous()) b = b.contiguous();

    auto out = torch::empty(a.sizes(), a.options());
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
            name="model_new_add_relu_folded_bn",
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
        self._add_relu_op = _get_add_relu_extension().add_relu
        self._fused_cache = None

    def train(self, mode=True):
        self._fused_cache = None
        return super().train(mode)

    @staticmethod
    def _fuse_conv_bn(conv, bn):
        scale = torch.rsqrt(bn.running_var + bn.eps)
        if bn.weight is not None:
            scale = scale * bn.weight
        weight = conv.weight * scale.reshape(-1, 1, 1, 1)

        conv_bias = conv.bias
        if conv_bias is None:
            conv_bias = torch.zeros_like(bn.running_mean)

        bias = (conv_bias - bn.running_mean) * scale
        if bn.bias is not None:
            bias = bias + bn.bias
        return weight.detach(), bias.detach()

    def _get_fused_params(self):
        convs = (self.conv1, self.conv2, self.downsample[0])
        bns = (self.bn1, self.bn2, self.downsample[1])

        tensors = []
        for conv, bn in zip(convs, bns):
            tensors.extend((conv.weight, bn.running_mean, bn.running_var))
            for tensor in (conv.bias, bn.weight, bn.bias):
                if tensor is not None:
                    tensors.append(tensor)

        key = tuple(
            (id(t), t.device, t.dtype, t._version)
            for t in tensors
        )
        if self._fused_cache is None or self._fused_cache[0] != key:
            params = tuple(
                self._fuse_conv_bn(conv, bn)
                for conv, bn in zip(convs, bns)
            )
            self._fused_cache = (key, params)
        return self._fused_cache[1]

    @staticmethod
    def _apply_fused_conv(x, conv, params):
        weight, bias = params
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
        bns = (self.bn1, self.bn2, self.downsample[1])
        can_fold = all(
            bn.track_running_stats
            and bn.running_mean is not None
            and bn.running_var is not None
            for bn in bns
        )
        use_folded_bn = (
            not self.training
            and not torch.is_grad_enabled()
            and can_fold
        )

        if use_folded_bn:
            p1, p2, pd = self._get_fused_params()
            out = self._apply_fused_conv(x, self.conv1, p1)
            out = self.relu(out)
            out = self._apply_fused_conv(out, self.conv2, p2)
            identity = self._apply_fused_conv(x, self.downsample[0], pd)
        else:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            identity = self.downsample(x)

        return _AddRelu.apply(out, identity, self._add_relu_op)
