import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


_residual_relu_cpp = r"""
torch::Tensor residual_relu_cuda(torch::Tensor a, torch::Tensor b);
"""

_residual_relu_cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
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
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "inputs must be contiguous");

    auto out = torch::empty(a.sizes(), a.options());
    const int64_t size = a.numel();

    if (size > 0) {
        constexpr int threads = 256;
        const int blocks = static_cast<int>((size + threads - 1) / threads);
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
    name="residual_relu_fused_ext",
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
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1,
            padding=1, bias=False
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

        # These caches are non-persistent: they are computed from the loaded
        # convolution and BatchNorm parameters when first needed.
        self.register_buffer("_w1_folded", None, persistent=False)
        self.register_buffer("_b1_folded", None, persistent=False)
        self.register_buffer("_w2_folded", None, persistent=False)
        self.register_buffer("_b2_folded", None, persistent=False)
        self.register_buffer("_wd_folded", None, persistent=False)
        self.register_buffer("_bd_folded", None, persistent=False)
        self._folded = False

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self._folded = False
        self._w1_folded = self._b1_folded = None
        self._w2_folded = self._b2_folded = None
        self._wd_folded = self._bd_folded = None
        return result

    @staticmethod
    @torch.no_grad()
    def _fold_conv_bn(conv, bn):
        scale = torch.rsqrt(bn.running_var + bn.eps)
        if bn.affine:
            scale = scale * bn.weight
            beta = bn.bias
        else:
            beta = torch.zeros_like(bn.running_mean)

        conv_bias = (
            conv.bias if conv.bias is not None
            else torch.zeros_like(bn.running_mean)
        )
        folded_weight = conv.weight * scale.reshape(-1, 1, 1, 1)
        folded_bias = (conv_bias - bn.running_mean) * scale + beta
        return folded_weight.contiguous(), folded_bias.contiguous()

    @torch.no_grad()
    def _prepare_folded_params(self):
        if self._folded:
            return

        self._w1_folded, self._b1_folded = self._fold_conv_bn(
            self.conv1, self.bn1
        )
        self._w2_folded, self._b2_folded = self._fold_conv_bn(
            self.conv2, self.bn2
        )
        self._wd_folded, self._bd_folded = self._fold_conv_bn(
            self.downsample[0], self.downsample[1]
        )
        self._folded = True

    @staticmethod
    def _conv_with_folded_params(x, conv, weight, bias):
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
        self._prepare_folded_params()

        out = self._conv_with_folded_params(
            x, self.conv1, self._w1_folded, self._b1_folded
        )
        out = self.relu(out)

        out = self._conv_with_folded_params(
            out, self.conv2, self._w2_folded, self._b2_folded
        )

        identity = self._conv_with_folded_params(
            x, self.downsample[0], self._wd_folded, self._bd_folded
        )

        return _residual_relu_ext.residual_relu_cuda(out, identity)
